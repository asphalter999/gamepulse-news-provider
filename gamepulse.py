
import calendar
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
    # Official & Platform-Specific Publishers
    {"name": "PlayStation Blog", "url": "https://blog.playstation.com/feed/", "tier": "official", "weight": 30},
    {"name": "Xbox Wire", "url": "https://news.xbox.com/en-us/feed/", "tier": "official", "weight": 30},
    {"name": "Nintendo Life", "url": "https://www.nintendolife.com/feeds/latest", "tier": "credible", "weight": 27},
    {"name": "RockstarINTEL", "url": "https://rockstarintel.com/feed/", "tier": "credible", "weight": 28},
    # Major Gaming & PC Tech Outlets
    {"name": "VGC", "url": "https://www.videogameschronicle.com/feed/", "tier": "credible", "weight": 26},
    {"name": "IGN", "url": "https://feeds.feedburner.com/ign/game-articles", "tier": "credible", "weight": 24},
    {"name": "Eurogamer", "url": "https://www.eurogamer.net/feed", "tier": "credible", "weight": 24},
    {"name": "Push Square", "url": "https://www.pushsquare.com/feeds/latest", "tier": "credible", "weight": 25},
    {"name": "Tom's Hardware", "url": "https://www.tomshardware.com/feeds/all", "tier": "credible", "weight": 26},
    {"name": "PC Gamer", "url": "https://www.pcgamer.com/rss/", "tier": "credible", "weight": 24},
    {"name": "The Verge Gaming", "url": "https://www.theverge.com/rss/games/index.xml", "tier": "credible", "weight": 23},
    # Leaks, Insider Drama & GPU/Hardware Rumor Hubs
    {"name": "Insider Gaming", "url": "https://insider-gaming.com/feed/", "tier": "rumor_hub", "weight": 26},
    {"name": "VideoCardz", "url": "https://videocardz.com/rss-feed", "tier": "rumor_hub", "weight": 25},
    {"name": "Wccftech", "url": "https://wccftech.com/feed/", "tier": "rumor_hub", "weight": 22},
    # Targeted Google News Queries for High-View Controversies & Leaks
    {
        "name": "Google News Gaming Drama",
        "url": "https://news.google.com/rss/search?q=(Nintendo+OR+PlayStation+OR+Xbox+OR+%22GTA+6%22+OR+Nvidia)+AND+(leak+OR+controversy+OR+price+OR+lawsuit+OR+delay+OR+shutdown)&hl=en-US&gl=US&ceid=US:en",
        "tier": "aggregator",
        "weight": 22,
    },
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
CANDIDATE_POOL_SIZE = 12
FINAL_PICKS = 2
MAX_AGE_HOURS = 72

RUMOR_KEYWORDS = (
    "rumor", "rumour", "leak", "leaked", "reportedly", "allegedly",
    "insider", "unconfirmed", "exploit", "jailbreak",
)

VIRAL_TRIGGERS = (
    "nintendo", "switch 2", "playstation", "ps5", "ps6", "xbox", "game pass",
    "gta 6", "gta vi", "rockstar", "steam", "valve", "nvidia", "rtx", "amd",
    "gpu", "vram", "ram", "dlss", "controversy", "backlash", "lawsuit", "sued",
    "price hike", "expensive", "shortage", "crisis", "cancelled", "canceled",
    "delayed", "shutdown", "layoffs", "anti-consumer", "ban", "banned",
    "killed", "dead", "broken", "unoptimized", "boycott", "exclusive",
)

LOW_VIEW_PENALTIES = (
    "review:", "guide:", "deals:", "eshop sale", "amazon prime",
    "wordle", "crossword", "soundtrack", "cosy", "cozy", "merch",
)


class SelectedShortItem(BaseModel):
    candidate_index: int
    verification_label: str
    viral_angle: str
    hindi_short_script: str


class ViralSelectionResponse(BaseModel):
    picks: List[SelectedShortItem]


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
            first_seen_utc TEXT,
            published_utc TEXT
        )
        """
    )
    try:
        conn.execute("ALTER TABLE seen_stories ADD COLUMN published_utc TEXT")
    except sqlite3.OperationalError:
        pass
    conn.commit()
    return conn


def normalize_title(title: str) -> str:
    cleaned = re.sub(r"[^a-z0-9\s]", "", title.lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def is_similar(a: str, b: str, threshold: float = 0.72) -> bool:
    return SequenceMatcher(None, a, b).ratio() >= threshold


def extract_published_info(entry: dict, now_utc: datetime) -> tuple[str, float]:
    parsed_time = entry.get("published_parsed") or entry.get("updated_parsed")
    if not parsed_time:
        return "Unknown Date", 24.0

    ts = calendar.timegm(parsed_time)
    pub_dt = datetime.fromtimestamp(ts, tz=timezone.utc)
    age_hours = max(0.0, (now_utc - pub_dt).total_seconds() / 3600.0)

    if age_hours < 1:
        age_label = f"{int(age_hours * 60)}m ago"
    elif age_hours < 48:
        age_label = f"{age_hours:.1f}h ago"
    else:
        age_label = f"{age_hours / 24:.1f}d ago"

    formatted = f"{pub_dt.strftime('%Y-%m-%d %H:%M UTC')} ({age_label})"
    return formatted, age_hours


def classify_status(title: str, tier: str) -> str:
    lower = title.lower()
    if tier == "official":
        return "Official Announcement"
    if any(k in lower for k in RUMOR_KEYWORDS):
        return "Rumor / Leak"
    if tier == "rumor_hub":
        return "Unconfirmed / Insider Report"
    return "Credible Reporting"


def fetch_top_candidates(conn: sqlite3.Connection) -> list[dict]:
    cur = conn.cursor()
    cur.execute("SELECT normalized_title FROM seen_stories")
    historical_titles = [row[0] for row in cur.fetchall()]

    now_utc = datetime.now(timezone.utc)
    clusters: list[dict] = []

    for src in SOURCES:
        try:
            feed = feedparser.parse(src["url"])
        except Exception as exc:
            print(f"Skipping {src['name']}: {exc}")
            continue

        for entry in feed.entries[:12]:
            title = entry.get("title", "").strip()
            link = entry.get("link", "").strip()
            summary = re.sub(r"<[^>]+>", "", entry.get("summary", ""))[:240].strip()
            if not title or not link:
                continue

            pub_display, age_hours = extract_published_info(entry, now_utc)
            if age_hours > MAX_AGE_HOURS:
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
            lower_title = title.lower()
            viral_bonus = sum(6 for kw in VIRAL_TRIGGERS if kw in lower_title)
            filler_penalty = sum(18 for bad in LOW_VIEW_PENALTIES if bad in lower_title)
            freshness_bonus = 14 if age_hours <= 12 else (8 if age_hours <= 24 else 0)

            if matched_cluster:
                if src["name"] not in matched_cluster["sources"]:
                    matched_cluster["sources"].append(src["name"])
                    matched_cluster["score"] += 15
                if status == "Official Announcement":
                    matched_cluster["status"] = "Official Announcement"
                if age_hours < matched_cluster["age_hours"]:
                    matched_cluster["age_hours"] = age_hours
                    matched_cluster["published_display"] = pub_display
            else:
                clusters.append(
                    {
                        "norm": norm,
                        "title": title,
                        "url": link,
                        "summary": summary,
                        "sources": [src["name"]],
                        "status": status,
                        "published_display": pub_display,
                        "age_hours": age_hours,
                        "score": src["weight"] + viral_bonus + freshness_bonus - filler_penalty,
                    }
                )

    clusters.sort(key=lambda x: x["score"], reverse=True)
    return clusters[:CANDIDATE_POOL_SIZE]


def select_and_script_hindi(candidates: list[dict]) -> tuple[list[dict], str]:
    if not candidates:
        return [], "None"

    gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()
    groq_key = os.environ.get("GROQ_API_KEY", "").strip()

    if not gemini_key and not groq_key:
        raise RuntimeError("Neither GEMINI_API_KEY nor GROQ_API_KEY is configured.")

    compact_pool = [
        {
            "candidate_index": idx,
            "published": c["published_display"],
            "title": c["title"],
            "initial_status": c["status"],
            "sources": c["sources"],
            "summary": c["summary"],
        }
        for idx, c in enumerate(candidates)
    ]

    prompt = (
        "You are a viral YouTube Shorts producer for an Indian gaming & tech creator (PS5 + GTX 1650 laptop).\n"
        "Model your topic selection and hook energy on top creators like @LazyAssassin, @VenomsTech, "
        "@jacobweeby, @ZachsTechTurf, @actuallycarterpcs, and @METAPCS.\n\n"
        f"From the {len(compact_pool)} fresh candidates below, pick ONLY the {FINAL_PICKS} stories with the "
        "HIGHEST YouTube view potential—prioritizing:\n"
        "- Nintendo, PlayStation, Xbox, Rockstar/GTA, or PC hardware/GPU/RAM controversies, leaks, price hikes, "
        "lawsuits, delays, anti-consumer moves, or major dev news.\n"
        "- REJECT boring/low-view filler (minor indie trailers, routine sales, generic reviews).\n\n"
        "For EACH of the 2 selected stories:\n"
        "1. Return its exact `candidate_index`.\n"
        "2. Set `verification_label` to 'Official Announcement', 'Credible Reporting', or 'Rumor / Leak'.\n"
        "3. Set `viral_angle` (1 short line explaining why gamers will click).\n"
        "4. Write `hindi_short_script` STRICTLY IN HINDI ONLY (natural conversational Hindi/Hinglish written "
        "in Roman script for easy teleprompter reading, 45–55 seconds / ~95–120 words—NO English sentences):\n"
        "   - 3-second high-energy scroll-stopping hook in Hindi\n"
        "   - Sharp, clear explanation of the controversy/news (if unconfirmed, explicitly warn 'ye abhi sirf leak/rumor hai')\n"
        "   - Bold creator take + comment-bait question in Hindi at the end.\n\n"
        f"Candidates:\n{json.dumps(compact_pool, indent=2)}"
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
                            "response_schema": ViralSelectionResponse,
                        },
                    )
                    parsed = ViralSelectionResponse.model_validate_json(resp.text)
                else:
                    schema_hint = (
                        '\nReturn ONLY valid JSON: {"picks": [{"candidate_index": 0, '
                        '"verification_label": "...", "viral_angle": "...", "hindi_short_script": "..."}]}'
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
                    parsed = ViralSelectionResponse.model_validate_json(
                        r.json()["choices"][0]["message"]["content"]
                    )

                selected_stories: list[dict] = []
                used_indices = set()
                for pick in parsed.picks:
                    idx = pick.candidate_index
                    if 0 <= idx < len(candidates) and idx not in used_indices:
                        used_indices.add(idx)
                        story = dict(candidates[idx])
                        story["status"] = pick.verification_label
                        story["viral_angle"] = pick.viral_angle
                        story["hindi_script"] = pick.hindi_short_script
                        selected_stories.append(story)

                if selected_stories:
                    label = f"{provider}/{model_name}"
                    print(f"Selected {len(selected_stories)} viral stories via {label}")
                    return selected_stories[:FINAL_PICKS], label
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


def export_to_google_sheets(stories: list[dict], model_used: str) -> None:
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
        ws = sh.add_worksheet(title="Top Stories", rows=500, cols=11)

    expected_headers = [
        "Run Date",
        "Published Date",
        "Rank",
        "Credibility / Status",
        "Viral Angle",
        "Score",
        "Sources",
        "Headline",
        "Source URL",
        "Hindi YT Short Script",
        "Model Used",
    ]

    existing_values = ws.get_all_values()
    if existing_values and existing_values[0] != expected_headers:
        migrated = [expected_headers]
        for old_row in existing_values[1:]:
            # Pad or align legacy 9-column rows cleanly
            padded = old_row + [""] * max(0, 9 - len(old_row))
            migrated.append([
                padded[0],           # Run Date
                "Legacy Run",        # Published Date
                padded[1],           # Rank
                padded[2],           # Credibility / Status
                "Legacy Entry",      # Viral Angle
                padded[3],           # Score
                padded[4],           # Sources
                padded[5],           # Headline
                padded[6],           # Source URL
                padded[7],           # Hindi YT Short Script
                padded[8],           # Model Used
            ])
        ws.clear()
        ws.update(range_name="A1", values=migrated)
        existing_values = migrated

    rows_to_append = []
    if not existing_values:
        rows_to_append.append(expected_headers)

    run_date = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    for rank, story in enumerate(stories, start=1):
        rows_to_append.append(
            [
                run_date,
                story["published_display"],
                rank,
                story["status"],
                story.get("viral_angle", ""),
                story["score"],
                ", ".join(story["sources"]),
                story["title"],
                story["url"],
                story.get("hindi_script", ""),
                model_used,
            ]
        )

    ws.append_rows(rows_to_append, value_input_option="USER_ENTERED")
    print(f"Appended {len(stories)} viral stories with Hindi Short scripts to Google Sheets.")


def save_to_sqlite(conn: sqlite3.Connection, stories: list[dict]) -> None:
    now_iso = datetime.now(timezone.utc).isoformat()
    cur = conn.cursor()
    for story in stories:
        cur.execute(
            """
            INSERT OR IGNORE INTO seen_stories
            (normalized_title, original_title, url, source, status, score, hindi_script, first_seen_utc, published_utc)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                story["norm"],
                story["title"],
                story["url"],
                ", ".join(story["sources"]),
                story["status"],
                story["score"],
                story.get("hindi_script", ""),
                now_iso,
                story["published_display"],
            ),
        )
    conn.commit()


def write_summary(stories: list[dict], model_used: str) -> None:
    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if not summary_path:
        return
    picked = "\n".join(
        f"{i + 1}. **[{s['status']}]** {s['title']} — *Published: {s['published_display']}* (`{', '.join(s['sources'])}`)"
        for i, s in enumerate(stories)
    )
    md = (
        f"## GamePulse Viral Radar Complete\n"
        f"- **Stories Added to Google Sheets:** {len(stories)}\n"
        f"- **Model Used:** `{model_used}`\n\n"
        f"### Selected High-View Topics\n{picked}\n"
    )
    with open(summary_path, "a", encoding="utf-8") as f:
        f.write(md + "\n")


def main() -> None:
    conn = init_db()
    candidates = fetch_top_candidates(conn)
    if not candidates:
        print("No fresh high-view stories found in the last 72 hours.")
        return

    selected_stories, model_used = select_and_script_hindi(candidates)
    export_to_google_sheets(selected_stories, model_used)
    save_to_sqlite(conn, selected_stories)
    write_summary(selected_stories, model_used)


if __name__ == "__main__":
    main()
