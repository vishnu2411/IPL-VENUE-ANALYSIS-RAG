import re
import os
import pandas as pd
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

# -----------------------------------------------------------------
# CONFIG
# -----------------------------------------------------------------

IPL_CSV    = "data/IPL.csv"
CHROMA_DIR = "./ipl_chroma_db"
COLLECTION = "ipl_cricket_all_venues"
LLM_MODEL  = "gemini-2.0-flash"

# -- Choose embedding model (uncomment one) -----------------------
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
# EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

MIN_INNINGS_BATTER = 3
MIN_MATCHES_BOWLER = 2

ALL_PHASES = ["Powerplay", "Middle", "Death"]

# -----------------------------------------------------------------
# VENUE ALIAS MAP
# -----------------------------------------------------------------

VENUE_ALIASES: dict[str, str] = {
    "wankhede"            : "Wankhede Stadium, Mumbai",
    "mumbai"              : "Wankhede Stadium, Mumbai",
    "eden gardens"        : "Eden Gardens, Kolkata",
    "eden"                : "Eden Gardens, Kolkata",
    "kolkata"             : "Eden Gardens, Kolkata",
    "chepauk"             : "MA Chidambaram Stadium, Chepauk, Chennai",
    "chennai"             : "MA Chidambaram Stadium, Chepauk, Chennai",
    "ma chidambaram"      : "MA Chidambaram Stadium, Chepauk, Chennai",
    "chinnaswamy"         : "M Chinnaswamy Stadium, Bengaluru",
    "bengaluru"           : "M Chinnaswamy Stadium, Bengaluru",
    "bangalore"           : "M Chinnaswamy Stadium, Bengaluru",
    "narendra modi"       : "Narendra Modi Stadium, Ahmedabad",
    "ahmedabad"           : "Narendra Modi Stadium, Ahmedabad",
    "arun jaitley"        : "Arun Jaitley Stadium, Delhi",
    "delhi"               : "Arun Jaitley Stadium, Delhi",
    "rajiv gandhi"        : "Rajiv Gandhi International Stadium, Uppal, Hyderabad",
    "hyderabad"           : "Rajiv Gandhi International Stadium, Uppal, Hyderabad",
    "uppal"               : "Rajiv Gandhi International Stadium, Uppal, Hyderabad",
    "sawai mansingh"      : "Sawai Mansingh Stadium, Jaipur",
    "jaipur"              : "Sawai Mansingh Stadium, Jaipur",
    "mohali"              : "Punjab Cricket Association IS Bindra Stadium, Mohali, Chandigarh",
    "pca"                 : "Punjab Cricket Association IS Bindra Stadium, Mohali, Chandigarh",
    "chandigarh"          : "Punjab Cricket Association IS Bindra Stadium, Mohali, Chandigarh",
    "dharamsala"          : "Himachal Pradesh Cricket Association Stadium, Dharamsala",
    "hpca"                : "Himachal Pradesh Cricket Association Stadium, Dharamsala",
    "guwahati"            : "Barsapara Cricket Stadium, Guwahati",
    "barsapara"           : "Barsapara Cricket Stadium, Guwahati",
    "lucknow"             : "Bharat Ratna Shri Atal Bihari Vajpayee Ekana Cricket Stadium, Lucknow",
    "ekana"               : "Bharat Ratna Shri Atal Bihari Vajpayee Ekana Cricket Stadium, Lucknow",
    "visakhapatnam"       : "Dr. Y.S. Rajasekhara Reddy ACA-VDCA Cricket Stadium, Visakhapatnam",
    "vizag"               : "Dr. Y.S. Rajasekhara Reddy ACA-VDCA Cricket Stadium, Visakhapatnam",
    "new chandigarh"      : "Maharaja Yadavindra Singh International Cricket Stadium, New Chandigarh",
    "maharaja yadavindra" : "Maharaja Yadavindra Singh International Cricket Stadium, New Chandigarh",
}


def resolve_venue(user_input: str, all_venues: list[str]) -> str | None:
    """Map free-text venue mention to exact CSV venue string."""
    from rapidfuzz import process as fuzz_process
    cleaned = user_input.strip().lower()
    if cleaned in VENUE_ALIASES:
        return VENUE_ALIASES[cleaned]
    venues_lower = [v.lower() for v in all_venues]
    result = fuzz_process.extractOne(cleaned, venues_lower)
    if result and result[1] >= 60:
        return all_venues[venues_lower.index(result[0])]
    return None


# -----------------------------------------------------------------
# STAT EXTRACTORS
# Parse numbers out of chunk text for ranking.
# Regex is safe here — we wrote the chunk format ourselves.
# -----------------------------------------------------------------

def extract_batter_stats(text: str) -> dict:
    """Pull runs, balls, avg, SR, HS from a batter_phase chunk."""
    # \d+\.?\d* matches "123" or "12.3" but stops before a trailing period
    runs   = re.search(r"(\d+) runs off",              text)
    balls  = re.search(r"off (\d+) balls",              text)
    avg    = re.search(r"batting avg (\d+\.?\d*)",      text)
    sr     = re.search(r"strike rate (\d+\.?\d*)",      text)
    hs     = re.search(r"highest score (\d+)",          text)
    inn    = re.search(r"(\d+) innings",                text)
    return {
        "runs"   : int(runs.group(1))   if runs   else 0,
        "balls"  : int(balls.group(1))  if balls  else 0,
        "avg"    : float(avg.group(1))  if avg    else 0.0,
        "sr"     : float(sr.group(1))   if sr     else 0.0,
        "hs"     : int(hs.group(1))     if hs     else 0,
        "innings": int(inn.group(1))    if inn    else 0,
    }


def extract_bowler_stats(text: str) -> dict:
    """Pull wickets, runs, economy, avg, SR from a bowler_phase chunk."""
    # Use \d+\.?\d* throughout — stops at sentence-ending period
    wkts  = re.search(r"(\d+) wickets",                text)
    runs  = re.search(r"(\d+) runs conceded",           text)
    econ  = re.search(r"economy (\d+\.?\d*)",           text)
    avg   = re.search(r"bowling avg (\d+\.?\d*|N/A)",   text)
    sr    = re.search(r"bowling SR (\d+\.?\d*|N/A)",    text)
    dot   = re.search(r"dot ball % (\d+\.?\d*)",        text)
    mtch  = re.search(r"(\d+) matches",                 text)
    return {
        "wickets" : int(wkts.group(1))                              if wkts else 0,
        "runs"    : int(runs.group(1))                              if runs else 0,
        "economy" : float(econ.group(1))                            if econ else 99.0,
        "avg"     : float(avg.group(1))  if avg  and avg.group(1)  != "N/A" else 99.0,
        "sr"      : float(sr.group(1))   if sr   and sr.group(1)   != "N/A" else 99.0,
        "dot_pct" : float(dot.group(1))                             if dot  else 0.0,
        "matches" : int(mtch.group(1))                              if mtch else 0,
    }


def extract_player_name(text: str) -> str:
    """Pull player name from the start of a chunk."""
    m = re.match(r"(?:Batter|Bowler) (.+?) in", text)
    return m.group(1).strip() if m else "Unknown"


# =================================================================
# STEP 1 — LOAD & CLEAN
# =================================================================

print("\n" + "=" * 60)
print("STEP 1 — Loading IPL.csv")
print("=" * 60)

df = pd.read_csv(IPL_CSV, low_memory=False)

for col in ["runs_batter", "balls_faced", "runs_bowler",
            "valid_ball", "runs_total", "bowler_wicket"]:
    df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)

df["striker_out"] = df["striker_out"].astype(bool)


def get_phase(over: int) -> str:
    if over <= 6:  return "Powerplay"
    if over <= 15: return "Middle"
    return "Death"


df["phase"]   = df["over"].apply(get_phase)
ALL_VENUES    = sorted(df["venue"].dropna().unique().tolist())

print(f"  Rows          : {len(df):,}")
print(f"  Matches       : {df['match_id'].nunique()}")
print(f"  Venues        : {len(ALL_VENUES)}")
print(f"  Seasons       : {sorted(df['season'].unique())}")
print(f"  Batters       : {df['batter'].nunique()}")
print(f"  Bowlers       : {df['bowler'].nunique()}")

# -----------------------------------------------------------------
# CHECK IF VECTOR DB ALREADY EXISTS
# -----------------------------------------------------------------

db_exists = os.path.isdir(CHROMA_DIR) and os.path.exists(
    os.path.join(CHROMA_DIR, "chroma.sqlite3")
)

# Define encoding kwargs — needed for embedder regardless of DB status
ENCODE_KWARGS = {"normalize_embeddings": True}

if db_exists:
    print("\n" + "=" * 60)
    print("[OK] Vector DB found -- skipping STEPS 2, 3, 4")
    print("=" * 60)
    print(f"  Loading from: {CHROMA_DIR}")
else:
    print("\n[INFO] Vector DB not found -- will create it (STEPS 2-4)")


# =================================================================
# STEP 2 — BUILD TEXT CHUNKS
# =================================================================

if not db_exists:
    print("\n" + "=" * 60)
    print("STEP 2 — Building chunks")
    print("=" * 60)

    all_docs: list[Document] = []

    # -- 2a. Match chunks ---------------------------------------------
    match_meta = (
        df.groupby("match_id").first().reset_index()[
            ["match_id", "date", "batting_team", "bowling_team", "venue",
             "city", "season", "match_won_by", "win_outcome",
             "toss_winner", "toss_decision", "player_of_match"]
        ]
    )
    phase_runs = (
        df.groupby(["match_id", "phase"])["runs_total"]
        .sum().unstack(fill_value=0).reset_index()
    )
    for col in ALL_PHASES:
        if col not in phase_runs.columns:
            phase_runs[col] = 0

    match_meta = match_meta.merge(phase_runs, on="match_id", how="left")

    for _, row in match_meta.iterrows():
        text = (
            f"IPL match on {row.date} at {row.venue} ({row.city}), "
            f"season {row.season}. "
            f"Teams: {row.batting_team} vs {row.bowling_team}. "
            f"Toss: {row.toss_winner} chose to {row.toss_decision}. "
            f"Result: {row.match_won_by} won — {row.win_outcome}. "
            f"Phase runs — Powerplay: {int(row.Powerplay)}, "
            f"Middle: {int(row.Middle)}, Death: {int(row.Death)}. "
            f"Player of Match: {row.player_of_match}."
        )
        all_docs.append(Document(
            page_content=text,
            metadata={
                "source"  : "ipl_csv",
                "type"    : "match",
                "venue"   : str(row.venue),
                "city"    : str(row.city),
                "season"  : int(row.season),
                "match_id": int(row.match_id),
            }
        ))

    print(f"  Match chunks              : {len(all_docs)}")

    # -- 2b. Batter x phase x venue -----------------------------------
    batter_count = 0

    for venue in ALL_VENUES:
        vdf  = df[df["venue"] == venue]
        city = vdf["city"].iloc[0] if not vdf.empty else venue

        for batter in vdf["batter"].unique():
            for phase in ALL_PHASES:
                sub     = vdf[(vdf["batter"] == batter) & (vdf["phase"] == phase)]
                innings = sub["match_id"].nunique()
                if innings < MIN_INNINGS_BATTER:
                    continue

                runs    = int(sub["runs_batter"].sum())
                balls_f = int(sub["balls_faced"].sum())
                wkts    = int(sub["striker_out"].sum())
                sr      = round(runs / balls_f * 100, 1) if balls_f else 0
                avg     = round(runs / wkts, 1) if wkts else runs
                hs      = int(sub.groupby("match_id")["runs_batter"].sum().max())
                fours   = int((sub["runs_batter"] == 4).sum())
                sixes   = int((sub["runs_batter"] == 6).sum())

                all_docs.append(Document(
                    page_content=(
                        f"Batter {batter} in {phase} overs at {venue} ({city}): "
                        f"{innings} innings, {runs} runs off {balls_f} balls, "
                        f"batting avg {avg}, strike rate {sr}, "
                        f"highest score {hs}, dismissed {wkts} times, "
                        f"{fours} fours and {sixes} sixes."
                    ),
                    metadata={
                        "source": "ipl_csv",
                        "type"  : "batter_phase",
                        "player": batter,
                        "phase" : phase,
                        "venue" : venue,
                        "city"  : city,
                    }
                ))
                batter_count += 1

    print(f"  Batter x phase x venue    : {batter_count}")

    # -- 2c. Bowler x phase x venue -----------------------------------
    bowler_count = 0

    for venue in ALL_VENUES:
        vdf  = df[df["venue"] == venue]
        city = vdf["city"].iloc[0] if not vdf.empty else venue

        for bowler in vdf["bowler"].unique():
            for phase in ALL_PHASES:
                sub            = vdf[(vdf["bowler"] == bowler) & (vdf["phase"] == phase)]
                matches_bowled = sub["match_id"].nunique()
                if matches_bowled < MIN_MATCHES_BOWLER:
                    continue

                wkts    = int(sub["bowler_wicket"].sum())
                runs    = int(sub["runs_bowler"].sum())
                balls   = int(sub["valid_ball"].sum())
                econ    = round(runs / (balls / 6), 2) if balls else 0
                avg     = round(runs / wkts, 1) if wkts else "N/A"
                sr      = round(balls / wkts, 1) if wkts else "N/A"
                dot_pct = round((sub["runs_total"] == 0).sum() / balls * 100, 1) if balls else 0

                all_docs.append(Document(
                    page_content=(
                        f"Bowler {bowler} in {phase} overs at {venue} ({city}): "
                        f"{matches_bowled} matches, {wkts} wickets, "
                        f"{runs} runs conceded off {balls} balls, "
                        f"economy {econ}, bowling avg {avg}, bowling SR {sr}, "
                        f"dot ball % {dot_pct}."
                    ),
                    metadata={
                        "source": "ipl_csv",
                        "type"  : "bowler_phase",
                        "player": bowler,
                        "phase" : phase,
                        "venue" : venue,
                        "city"  : city,
                    }
                ))
                bowler_count += 1

    print(f"  Bowler x phase x venue    : {bowler_count}")
    print(f"  Total chunks              : {len(all_docs)}")


    # =================================================================
    # STEP 3 — EMBED LOCALLY
    # =================================================================

    print("\n" + "=" * 60)
    print("STEP 3 — Generating embeddings  (local, no API needed)")
    print("=" * 60)

    embedder = HuggingFaceEmbeddings(
        model_name=EMBED_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs=ENCODE_KWARGS,
    )

    print(f"  Model  : {EMBED_MODEL}  (384-dim, local)")
    print(f"  Cost   : $0.00")
    print(f"  Note   : First run downloads ~90MB model, cached after that.")
    print(f"  Chunks : {len(all_docs)} — embedding now (1-3 min on CPU)...")


    # =================================================================
    # STEP 4 — STORE IN CHROMADB
    # =================================================================

    print("\n" + "=" * 60)
    print("STEP 4 — Building ChromaDB vector store")
    print("=" * 60)

    vectordb = Chroma.from_documents(
        documents=all_docs,
        embedding=embedder,
        persist_directory=CHROMA_DIR,
        collection_name=COLLECTION,
    )

    print(f"  Stored {vectordb._collection.count():,} vectors  ->  '{CHROMA_DIR}'")
else:
    print("\n" + "=" * 60)
    print("STEPS 2-4 — SKIPPED (using existing vector DB)")
    print("=" * 60)


# =================================================================
# PHASE-WISE RETRIEVAL ENGINE  (used by Steps 5-7)
# =================================================================

def _get_db() -> Chroma:
    """Load the persisted ChromaDB with the query embedder."""
    query_embedder = HuggingFaceEmbeddings(
        model_name=EMBED_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs=ENCODE_KWARGS,
    )
    return Chroma(
        persist_directory=CHROMA_DIR,
        embedding_function=query_embedder,
        collection_name=COLLECTION,
    )


def _deduplicate(docs: list[Document]) -> list[Document]:
    """Remove duplicate chunks by exact page_content match."""
    seen, unique = set(), []
    for doc in docs:
        key = doc.page_content.strip()
        if key not in seen:
            seen.add(key)
            unique.append(doc)
    return unique


def _detect_type(query: str) -> str:
    """
    Detect whether the query is about batters, bowlers, or matches.
    Used to set the metadata type filter automatically.
    """
    q = query.lower()
    bowler_kw = {"bowl", "bowler", "wicket", "economy", "econ", "dot", "concede"}
    batter_kw = {"bat", "batter", "run", "score", "strike", "avg", "average",
                 "boundary", "four", "six", "innings", "highest"}
    match_kw  = {"match", "result", "toss", "winner", "won", "game"}

    if any(k in q for k in bowler_kw):
        return "bowler_phase"
    if any(k in q for k in batter_kw):
        return "batter_phase"
    if any(k in q for k in match_kw):
        return "match"
    return "batter_phase"   # default


def retrieve_phase_wise(
    venue_input : str,
    query       : str,
    top_n       : int = 5,
    doc_type    : str | None = None,
) -> dict[str, list[dict]]:
    
    """
    Returns:
        {
          "venue"    : resolved venue string,
          "type"     : "batter_phase" | "bowler_phase",
          "Powerplay": [ranked dict list],
          "Middle"   : [ranked dict list],
          "Death"    : [ranked dict list],
        }
    """
    resolved = resolve_venue(venue_input, ALL_VENUES)
    dtype    = doc_type or _detect_type(query)

    print(f"\n  [venue] '{venue_input}'  ->  '{resolved or 'NOT FOUND — using all venues'}'")
    print(f"  [type]  detected '{dtype}'")

    # Filter DataFrame to this venue (or all venues if unresolved)
    vdf = df[df["venue"] == resolved] if resolved else df

    results: dict = {
        "venue": resolved or "all venues",
        "type" : dtype,
    }

    for phase in ALL_PHASES:
        pdf = vdf[vdf["phase"] == phase]   # phase slice

        if dtype == "batter_phase":
            # Aggregate every batter who appeared at this venue+phase
            agg = (
                pdf.groupby("batter")
                .agg(
                    runs    = ("runs_batter",  "sum"),
                    balls   = ("balls_faced",  "sum"),
                    wkts    = ("striker_out",  "sum"),
                    innings = ("match_id",     "nunique"),
                )
                .reset_index()
            )
            # Highest score per batter per match, then take the max
            hs = (
                pdf.groupby(["batter", "match_id"])["runs_batter"]
                .sum()
                .reset_index()
                .groupby("batter")["runs_batter"]
                .max()
                .reset_index()
                .rename(columns={"runs_batter": "hs"})
            )
            agg = agg.merge(hs, on="batter", how="left")

            # Apply minimum innings filter
            agg = agg[agg["innings"] >= MIN_INNINGS_BATTER].copy()

            agg["sr"]  = (agg["runs"] / agg["balls"] * 100).round(1)
            agg["avg"] = agg.apply(
                lambda r: round(r["runs"] / r["wkts"], 1) if r["wkts"] > 0 else float(r["runs"]),
                axis=1,
            )

            # Rank: runs DESC, SR DESC as tiebreaker
            agg = agg.sort_values(["runs", "sr"], ascending=[False, False])

            results[phase] = [
                {
                    "player" : row["batter"],
                    "phase"  : phase,
                    "venue"  : resolved or "all venues",
                    "runs"   : int(row["runs"]),
                    "balls"  : int(row["balls"]),
                    "avg"    : float(row["avg"]),
                    "sr"     : float(row["sr"]),
                    "hs"     : int(row["hs"]),
                    "innings": int(row["innings"]),
                }
                for _, row in agg.head(top_n).iterrows()
            ]

        else:  # bowler_phase
            agg = (
                pdf.groupby("bowler")
                .agg(
                    wickets = ("bowler_wicket", "sum"),
                    runs    = ("runs_bowler",   "sum"),
                    balls   = ("valid_ball",    "sum"),
                    matches = ("match_id",      "nunique"),
                )
                .reset_index()
            )

            # Apply minimum matches filter
            agg = agg[agg["matches"] >= MIN_MATCHES_BOWLER].copy()

            agg["economy"] = (agg["runs"] / (agg["balls"] / 6)).round(2)
            agg["avg"]     = agg.apply(
                lambda r: round(r["runs"] / r["wickets"], 1) if r["wickets"] > 0 else 99.0,
                axis=1,
            )
            agg["sr"]      = agg.apply(
                lambda r: round(r["balls"] / r["wickets"], 1) if r["wickets"] > 0 else 99.0,
                axis=1,
            )
            agg["dot_pct"] = (
                pdf.groupby("bowler")
                .apply(lambda g: round((g["runs_total"] == 0).sum() / len(g) * 100, 1))
                .reset_index(name="dot_pct")
                .set_index("bowler")["dot_pct"]
                .reindex(agg["bowler"])
                .fillna(0)
                .values
            )

            # Rank: wickets DESC, economy ASC as tiebreaker
            agg = agg.sort_values(["wickets", "economy"], ascending=[False, True])

            results[phase] = [
                {
                    "player"  : row["bowler"],
                    "phase"   : phase,
                    "venue"   : resolved or "all venues",
                    "wickets" : int(row["wickets"]),
                    "runs"    : int(row["runs"]),
                    "economy" : float(row["economy"]),
                    "avg"     : float(row["avg"]),
                    "sr"      : float(row["sr"]),
                    "dot_pct" : float(row["dot_pct"]),
                    "matches" : int(row["matches"]),
                }
                for _, row in agg.head(top_n).iterrows()
            ]

    return results


def print_phase_wise(results: dict, top_n: int = 5) -> None:
    """Pretty-print ranked phase-wise results to the terminal."""
    venue = results["venue"]
    dtype = results["type"]
    kind  = "Batters" if dtype == "batter_phase" else "Bowlers"

    print(f"\n{'='*60}")
    print(f"  Top {top_n} {kind} at {venue}  — Phase-wise Rankings")
    print(f"{'='*60}")

    for phase in ALL_PHASES:
        rows = results.get(phase, [])
        phase_label = {"Powerplay": "[PP] Powerplay (Ov 1-6)",
                       "Middle"   : "[M]  Middle   (Ov 7-15)",
                       "Death"    : "[D]  Death    (Ov 16-20)"}[phase]
        print(f"\n  {phase_label}")
        print(f"  {'Rank':<5} {'Player':<22}", end="")

        if dtype == "batter_phase":
            print(f"{'Runs':>6} {'Balls':>6} {'Avg':>7} {'SR':>7} {'HS':>5} {'Inn':>5}")
            print(f"  {'-'*70}")
            for i, r in enumerate(rows, 1):
                print(f"  {i:<5} {r['player']:<22}"
                      f"{r['runs']:>6} {r['balls']:>6} "
                      f"{r['avg']:>7} {r['sr']:>7} "
                      f"{r['hs']:>5} {r['innings']:>5}")
        else:
            print(f"{'Wkts':>6} {'Runs':>6} {'Econ':>7} {'Avg':>7} {'SR':>7} {'Dot%':>6}")
            print(f"  {'-'*72}")
            for i, r in enumerate(rows, 1):
                print(f"  {i:<5} {r['player']:<22}"
                      f"{r['wickets']:>6} {r['runs']:>6} "
                      f"{r['economy']:>7} {r['avg']:>7} "
                      f"{r['sr']:>7} {r['dot_pct']:>6}")

    print()


def get_venue_retriever(venue_input: str, k: int = 8):
    db       = _get_db()
    resolved = resolve_venue(venue_input, ALL_VENUES)
    flt      = {"venue": {"$eq": resolved}} if resolved else None
    kwargs   = {"k": k}
    if flt:
        kwargs["filter"] = flt
    print(f"  [venue] '{venue_input}'  ->  '{resolved or 'NOT FOUND'}'")
    return db.as_retriever(search_type="similarity", search_kwargs=kwargs)