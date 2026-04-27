import os
import sys
import hashlib
from datetime import datetime
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.messages import HumanMessage

# Load environment variables
load_dotenv()

# Import production config and logging
try:
    from config import (
        GROQ_API_KEY, LLM_MODEL, LLM_TEMPERATURE, LLM_MAX_TOKENS,
        API_HOST, API_PORT, DEBUG_MODE
    )
    from logger_config import get_logger
except ImportError as e:
    print(f"Error importing config: {e}")
    sys.exit(1)

logger = get_logger("main")

# Import everything built in Steps 1-4
try:
    from pipeline import (
        retrieve_phase_wise,
        get_venue_retriever,
        resolve_venue,
        ALL_VENUES,
        df,
        ALL_PHASES,
    )
    logger.info("[OK] Pipeline modules imported successfully")
except Exception as e:
    logger.error(f"Failed to import pipeline: {e}")
    sys.exit(1)

# Import stats service
try:
    from stats_service import (
        calculate_stats_by_venue,
    )
    logger.info("[OK] Stats service imported successfully")
except Exception as e:
    logger.error(f"Failed to import stats service: {e}")
    sys.exit(1)

# Set Groq API key
os.environ["GROQ_API_KEY"] = GROQ_API_KEY


# =================================================================
# STEP 5 — RETRIEVE ALL CONTEXT
# =================================================================

def build_context(venue_input: str, matchup: str | None = None) -> dict:
    """
    Gather all structured context needed for the LLM narrative.

    Returns a dict with:
      - venue           : resolved venue string
      - batter_results  : phase-wise top-5 batter stats (from DataFrame)
      - bowler_results  : phase-wise top-5 bowler stats (from DataFrame)
      - phase_dynamics  : run rate, wicket count, boundary % per phase
      - vector_context  : free-text chunks from ChromaDB (match summaries)
    """
    resolved = resolve_venue(venue_input, ALL_VENUES)
    if not resolved:
        raise ValueError(f"Could not resolve venue: '{venue_input}'")

    # -- Structured stats (direct DataFrame — guaranteed accurate) --
    batter_results = retrieve_phase_wise(
        venue_input=venue_input,
        query="top batters phase wise",
        top_n=5,
        doc_type="batter_phase",
    )
    bowler_results = retrieve_phase_wise(
        venue_input=venue_input,
        query="top bowlers phase wise",
        top_n=5,
        doc_type="bowler_phase",
    )

    # -- Phase dynamics (run rate, wickets, boundary %) ------------
    vdf = df[df["venue"] == resolved]
    phase_dynamics = {}
    for phase in ALL_PHASES:
        pdf = vdf[vdf["phase"] == phase]
        balls  = int(pdf["valid_ball"].sum())
        runs   = int(pdf["runs_total"].sum())
        wkts   = int(pdf["bowler_wicket"].sum())
        bdries = int(pdf[pdf["runs_batter"].isin([4, 6])].shape[0])
        rr     = round(runs / (balls / 6), 2) if balls else 0
        b_pct  = round(bdries / balls * 100, 1) if balls else 0
        matches = pdf["match_id"].nunique()
        phase_dynamics[phase] = {
            "run_rate"      : rr,
            "total_wickets" : wkts,
            "avg_wickets"   : round(wkts / matches, 1) if matches else 0,
            "boundary_pct"  : b_pct,
            "matches"       : matches,
        }

    # -- Vector context (match summaries for narrative flavour) ----
    retriever     = get_venue_retriever(venue_input, k=6)
    query_text    = f"match results {matchup or ''} at {resolved}"
    vector_docs   = retriever.invoke(query_text)
    vector_context = "\n".join(d.page_content for d in vector_docs)

    return {
        "venue"          : resolved,
        "matchup"        : matchup or "all teams",
        "batter_results" : batter_results,
        "bowler_results" : bowler_results,
        "phase_dynamics" : phase_dynamics,
        "vector_context" : vector_context,
    }


# =================================================================
# STEP 6 — BUILD THE LLM CHAIN
# =================================================================

logger.info(f"Initializing LLM: {LLM_MODEL}")

llm = ChatGroq(
    model=LLM_MODEL,
    temperature=LLM_TEMPERATURE,
    max_tokens=LLM_MAX_TOKENS,
    api_key=GROQ_API_KEY,
)


FANTASY_ANALYST_PROMPT = PromptTemplate(
    input_variables=[
        "venue", "matchup", "phase_dynamics",
        "batter_stats", "bowler_stats", "vector_context"
    ],
    template="""
You are an elite IPL cricket analyst producing a fantasy-11 phase-wise breakdown.
This is HISTORICAL data — use PAST TENSE throughout. Do NOT use future tense.
 
CRITICAL RULES (never break these):
1. NEVER mention any player's name. Describe their PLAYING STYLE, ROLE, and STATS instead.
   WRONG: "Virat Kohli scored 89 runs"
   RIGHT: "The anchor batter who rotates strike and erupts in boundaries scored 89 runs"
2. AGGREGATE BY ARCHETYPE: Do not simply list individual anonymized players
   (e.g., do not say "one anchor scored 50, another scored 40"). Instead, group
   the top players by their PLAYING STYLE / ROLE (e.g., "Aggressive Pace-Hitters",
   "Steady Anchors", "Left-arm Orthodox Spinners") and COMBINE their stats to show
   how that specific archetype performed as a whole.
   WRONG: "One anchor scored 89 runs at 140 SR. Another anchor scored 45 runs at 130 SR."
   RIGHT: "The steady top-order anchors dominated this phase, accumulating a combined
           134 runs while maintaining a collective strike rate of 136."
3. Every section must end with a "Fantasy Pick Signal" — which TYPE of player to pick.
4. Use past tense: "scored", "took", "struck at", "dominated"
5. CRICKET TERMINOLOGY — these rules are non-negotiable:
   - Dot balls are BOWLED by bowlers, never "conceded".
     WRONG: "conceded 17 dot balls"   RIGHT: "bowled 17 dot balls"
   - Boundaries (fours and sixes) are CONCEDED by bowlers, never "bowled".
     WRONG: "bowled 12 boundaries"    RIGHT: "conceded 12 boundaries"
   - Runs are CONCEDED by bowlers and SCORED by batters.
   - Wickets are TAKEN by bowlers and LOST by batting sides.
6. Mention run rates, boundary %, and avg wickets per match in the phase dynamics.
7. Be vivid and analytical — this is for serious fantasy players.
 
====================
CONTEXT DATA
====================
 
Venue        : {venue}
Matchup      : {matchup}
 
Phase dynamics (factual — use these numbers):
{phase_dynamics}
 
Top batters by phase (factual — group by style, combine stats):
{batter_stats}
 
Top bowlers by phase (factual — group by style, combine stats):
{bowler_stats}
 
Supporting match context:
{vector_context}
 
====================
OUTPUT FORMAT (follow exactly)
====================
 
### ⚔️ Overall Phase Dynamics ({matchup} at {venue})
 
* **Powerplay:** [run rate from data]. [1-2 sentences on the battle — pace vs openers]
* **Middle Overs:** [run rate from data]. [1-2 sentences on spin vs anchor batters]
* **Death Overs:** [run rate from data]. [1-2 sentences on carnage / slower balls]
 
---
 
### 🏏 Phase 1: Powerplay (Overs 1-6)
**The Battle:** [describe the contest in this phase]
 
* **The Batting Masters:**
  * **[Archetype 1, e.g., Aggressive Swing-Hitters]:** [Combined stats and impact — remember: they SCORED runs, STRUCK at X SR]
  * **[Archetype 2, e.g., Steady Anchors]:** [Combined stats and impact]
* **The Bowling Enforcers:**
  * **[Archetype 1, e.g., Hard-Length Swing Pacers]:** [Combined stats — they TOOK wickets, BOWLED dot balls, CONCEDED X runs at economy Y]
  * **[Archetype 2, e.g., Powerplay Spinners]:** [Combined stats and impact]
 
🎯 **Fantasy Pick Signal (Powerplay):** [Which TYPE of player is the best fantasy pick here and why]
 
---
 
### 🏏 Phase 2: Middle Overs (Overs 7-15)
**The Battle:** [describe the contest]
 
* **The Batting Masters:**
  * **[Archetype 1]:** [Combined stats — SCORED, STRUCK at, accumulated]
  * **[Archetype 2]:** [Combined stats]
* **The Bowling Enforcers:**
  * **[Archetype 1]:** [Combined stats — TOOK wickets, BOWLED dots, CONCEDED boundaries]
  * **[Archetype 2]:** [Combined stats]
 
🎯 **Fantasy Pick Signal (Middle):** [Fantasy pick recommendation — player type]
 
---
 
### 🏏 Phase 3: Death Overs (Overs 16-20)
**The Battle:** [describe the contest]
 
* **The Batting Masters:**
  * **[Archetype 1, e.g., Pace-Hitting Finishers]:** [Combined stats]
  * **[Archetype 2, e.g., Unorthodox 360-degree Hitters]:** [Combined stats]
* **The Bowling Enforcers:**
  * **[Archetype 1, e.g., Yorker Specialists]:** [Combined stats — BOWLED yorkers, CONCEDED X runs]
  * **[Archetype 2, e.g., Off-Pace Variation Bowlers]:** [Combined stats]
 
🎯 **Fantasy Pick Signal (Death):** [Fantasy pick recommendation — player type]
 
---
 
### 🏆 Overall Fantasy 11 Strategy for {venue}:
[3-4 sentences on the ideal fantasy team composition for this venue based on all phases,
specifying exactly how many of each archetype to draft]
"""
)


def _format_batter_stats(batter_results: dict) -> str:
    """Convert batter results dict into readable text for the prompt."""
    lines = []
    for phase in ALL_PHASES:
        rows = batter_results.get(phase, [])
        lines.append(f"\n{phase} overs — top batters:")
        for i, r in enumerate(rows, 1):
            lines.append(
                f"  #{i}: {r['runs']} runs off {r['balls']} balls | "
                f"avg {r['avg']} | SR {r['sr']} | HS {r['hs']} | "
                f"{r['innings']} innings"
            )
    return "\n".join(lines)


def _format_bowler_stats(bowler_results: dict) -> str:
    """Convert bowler results dict into readable text for the prompt."""
    lines = []
    for phase in ALL_PHASES:
        rows = bowler_results.get(phase, [])
        lines.append(f"\n{phase} overs — top bowlers:")
        for i, r in enumerate(rows, 1):
            lines.append(
                f"  #{i}: {r['wickets']} wkts | economy {r['economy']} | "
                f"avg {r['avg']} | SR {r['sr']} | dot% {r['dot_pct']} | "
                f"{r['matches']} matches"
            )
    return "\n".join(lines)


def _format_phase_dynamics(phase_dynamics: dict) -> str:
    """Format phase dynamics for the prompt."""
    lines = []
    for phase, d in phase_dynamics.items():
        lines.append(
            f"  {phase}: RR {d['run_rate']} | avg wickets/match {d['avg_wickets']} | "
            f"boundary% {d['boundary_pct']} | total matches {d['matches']}"
        )
    return "\n".join(lines)


# =================================================================
# STEP 6 (continued) — MAIN ANALYZE FUNCTION
# =================================================================

def analyze(venue_input: str, matchup: str | None = None) -> str:
    print(f"\n{'='*60}")
    print(f"  Analyzing: {matchup or 'All teams'} at {venue_input}")
    print(f"{'='*60}")

    # Step 5: Retrieve
    context = build_context(venue_input, matchup)

    # Step 6: Format context for prompt
    batter_text  = _format_batter_stats(context["batter_results"])
    bowler_text  = _format_bowler_stats(context["bowler_results"])
    dynamics_text = _format_phase_dynamics(context["phase_dynamics"])

    prompt_text = FANTASY_ANALYST_PROMPT.format(
        venue          = context["venue"],
        matchup        = context["matchup"],
        phase_dynamics = dynamics_text,
        batter_stats   = batter_text,
        bowler_stats   = bowler_text,
        vector_context = context["vector_context"][:2000],  # cap to avoid token overflow
    )

    # Step 6: Call LLM
    print("  Calling LLM...")
    response = llm.invoke([HumanMessage(content=prompt_text)])
    narrative = response.content

    print("  Done.\n")
    return narrative


# =================================================================
# STEP 7 — FASTAPI ENDPOINT
# =================================================================

app = FastAPI(
    title      = "IPL Cricket Fantasy Analyst API",
    description= "Phase-wise cricket analysis for fantasy-11 team selection",
    version    = "1.0.0",
    debug      = DEBUG_MODE,
)

# Add CORS middleware for development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"] if DEBUG_MODE else ["localhost", "127.0.0.1"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

logger.info(f"FastAPI app initialized (debug={DEBUG_MODE})")


class AnalyzeRequest(BaseModel):
    venue  : str = Field(..., description="e.g., 'Chinnaswamy', 'Wankhede', 'delhi'")
    matchup: str | None = Field(None, description="e.g., 'RCB vs GT' (optional)")


class AnalyzeResponse(BaseModel):
    venue    : str
    matchup  : str
    narrative: str
    stored_at: datetime | None = None


@app.post("/analyze", response_model=AnalyzeResponse)
async def analyze_endpoint(req: AnalyzeRequest):
    try:
        logger.info(f"Analyze request: venue={req.venue}, matchup={req.matchup}")
        
        narrative = analyze(req.venue, req.matchup)
        resolved  = resolve_venue(req.venue, ALL_VENUES) or req.venue
        
        response = AnalyzeResponse(
            venue    = resolved,
            matchup  = req.matchup or "all teams",
            narrative= narrative,
            stored_at= datetime.utcnow(),
        )
        
        logger.info(f"Analysis complete for {resolved}")
        return response
        
    except ValueError as e:
        logger.warning(f"Validation error: {e}")
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Unexpected error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Analysis error: {str(e)}")


@app.get("/venues")
async def list_venues():
    """GET /venues — returns all available venues in the dataset."""
    logger.debug("Retrieving venues list")
    return {"venues": ALL_VENUES, "count": len(ALL_VENUES)}


@app.get("/health")
async def health():
    """GET /health — comprehensive health check."""
    return {
        "status"    : "healthy",
        "timestamp" : datetime.utcnow().isoformat(),
        "llm"       : {
            "provider": "Groq",
            "model"   : LLM_MODEL,
            "status"  : "ready",
        },
        "database"  : {
            "venues" : len(ALL_VENUES),
            "data_rows": len(df) if df is not None else 0,
        },
        "version"   : "1.0.0",
    }


# =================================================================
# RESPONSE MODELS FOR PHASE-WISE STATS
# =================================================================

class BatterStats(BaseModel):
    """Individual batter statistics for a phase."""
    player: str
    phase: str
    venue: str
    runs: int
    balls: int
    avg: float
    sr: float
    hs: int
    innings: int


class BowlerStats(BaseModel):
    """Individual bowler statistics for a phase."""
    player: str
    phase: str
    venue: str
    wickets: int
    runs: int
    economy: float
    avg: float
    sr: float
    dot_pct: float
    matches: int


class PhaseWiseStatsResponse(BaseModel):
    """Complete phase-wise stats for a venue with top 5 batters and bowlers."""
    venue: str
    powerplay_batters: list[BatterStats]
    middle_batters: list[BatterStats]
    death_batters: list[BatterStats]
    powerplay_bowlers: list[BowlerStats]
    middle_bowlers: list[BowlerStats]
    death_bowlers: list[BowlerStats]
    timestamp: datetime


# =================================================================
# NEW PHASE-WISE STATS ENDPOINT
# =================================================================

@app.get("/phase-wise-stats", response_model=PhaseWiseStatsResponse)
async def phase_wise_stats_endpoint(venue: str):
    """
    GET /phase-wise-stats?venue=<venue_name>
    
    Returns top 5 batters and bowlers for each phase (Powerplay, Middle, Death).
    
    Query params:
      - venue (required): e.g., 'Chinnaswamy', 'Mumbai', 'Delhi', etc.
    
    Response: Structured phase-wise statistics with top performers.
    """
    try:
        logger.info(f"Phase-wise stats request for venue: {venue}")
        
        # Resolve venue name
        resolved = resolve_venue(venue, ALL_VENUES)
        if not resolved:
            logger.warning(f"Could not resolve venue: '{venue}'")
            raise HTTPException(
                status_code=400,
                detail=f"Venue '{venue}' not found. Try one of: {', '.join(ALL_VENUES[:5])}..."
            )
        
        # Retrieve top 5 batters and bowlers for each phase
        batter_results = retrieve_phase_wise(
            venue_input=venue,
            query="top batters phase wise",
            top_n=5,
            doc_type="batter_phase",
        )
        
        bowler_results = retrieve_phase_wise(
            venue_input=venue,
            query="top bowlers phase wise",
            top_n=5,
            doc_type="bowler_phase",
        )
        
        # Build response with converted types
        response = PhaseWiseStatsResponse(
            venue=resolved,
            powerplay_batters=[BatterStats(**b) for b in batter_results.get("Powerplay", [])],
            middle_batters=[BatterStats(**b) for b in batter_results.get("Middle", [])],
            death_batters=[BatterStats(**b) for b in batter_results.get("Death", [])],
            powerplay_bowlers=[BowlerStats(**b) for b in bowler_results.get("Powerplay", [])],
            middle_bowlers=[BowlerStats(**b) for b in bowler_results.get("Middle", [])],
            death_bowlers=[BowlerStats(**b) for b in bowler_results.get("Death", [])],
            timestamp=datetime.utcnow(),
        )
        
        logger.info(f"Phase-wise stats retrieved for {resolved}")
        return response
        
    except ValueError as e:
        logger.warning(f"Validation error: {e}")
        raise HTTPException(status_code=400, detail=str(e))
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Unexpected error in phase-wise stats: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Error retrieving stats: {str(e)}")


# =================================================================
# RESPONSE MODELS FOR MATCH STATISTICS
# =================================================================

class MatchScoreResponse(BaseModel):
    """Match score statistics response."""
    avg_first_innings_score: float
    avg_second_innings_score: float
    highest_first_innings: int
    lowest_first_innings: int
    highest_second_innings: int
    lowest_second_innings: int
    total_matches: int
    avg_score_differential: float


class PhaseScoresResponse(BaseModel):
    """Phase-wise score response."""
    phase: str
    avg_score: float
    highest_score: int
    lowest_score: int
    avg_runs_per_over: float


class MatchStatsWithInsightsResponse(BaseModel):
    """Complete match stats with LLM-generated insights."""
    data_source: str
    match_stats: MatchScoreResponse
    phase_stats: list[PhaseScoresResponse]
    llm_insights: str
    timestamp: datetime


# =================================================================
# LLM PROMPT FOR STATS INSIGHTS
# =================================================================

STATS_INSIGHTS_PROMPT = PromptTemplate(
    input_variables=["match_stats", "phase_stats"],
    template="""
You are an IPL cricket analyst. Given the aggregate statistics below, generate a 
comprehensive narrative analysis focusing on scoring patterns, phase strategies, 
and key insights for fantasy cricket and match prediction.

CRITICAL RULES:
1. Use PAST TENSE — this is historical data analysis
2. Be analytical and data-driven
3. Mention specific numbers and percentages
4. Highlight scoring trends across phases
5. Provide actionable insights for teams and fantasy players

====================
STATISTICS DATA
====================

Match Statistics (All Matches):
{match_stats}

Phase-wise Scoring (All Matches):
{phase_stats}

====================
ANALYSIS REQUIREMENTS
====================

Structure your response as follows:

### [C1] Overall Scoring Landscape
- Describe the average first and second innings scores
- Comment on the score differential pattern
- Identify the range (highest vs lowest)
- Deduce what this reveals about match competitiveness

### [C2] Phase-wise Scoring Breakdown
- Analyze each phase separately (Powerplay, Middle, Death)
- Compare runs per over across phases
- Highlight which phase is most aggressive
- Explain the strategic implications

### [C3] Key Insights for Fantasy Cricket
- Based on phase performance, which phase should fantasy players focus on?
- What score range indicates a strong first innings?
- How do chases typically progress?

### [C4] Strategic Patterns
- Identify any anomalies or surprising patterns
- Suggest what teams should prioritize (batting first vs second?)
- Comment on the predictability of match outcomes based on phase scores

Be vivid, analytical, and use cricket terminology precisely.
"""
)


def _generate_stats_insights(match_stats: dict, phase_stats: list) -> str:
    """Generate LLM insights from stats data."""
    logger.info("Generating LLM insights for stats...")
    
    # Format stats for the prompt
    match_stats_text = "\n".join([
        f"  - Average 1st Innings: {match_stats['avg_first_innings_score']} runs",
        f"  - Average 2nd Innings: {match_stats['avg_second_innings_score']} runs",
        f"  - Highest 1st Innings: {match_stats['highest_first_innings']} runs",
        f"  - Lowest 1st Innings: {match_stats['lowest_first_innings']} runs",
        f"  - Highest 2nd Innings: {match_stats['highest_second_innings']} runs",
        f"  - Lowest 2nd Innings: {match_stats['lowest_second_innings']} runs",
        f"  - Score Differential (avg): {match_stats['avg_score_differential']} runs",
        f"  - Total Matches Analyzed: {match_stats['total_matches']}",
    ])
    
    phase_stats_text = "\n".join([
        f"  {ps['phase']}:\n"
        f"    - Average Score: {ps['avg_score']} runs\n"
        f"    - Highest Score: {ps['highest_score']} runs\n"
        f"    - Lowest Score: {ps['lowest_score']} runs\n"
        f"    - Runs per Over: {ps['avg_runs_per_over']}"
        for ps in phase_stats
    ])
    
    prompt_text = STATS_INSIGHTS_PROMPT.format(
        match_stats=match_stats_text,
        phase_stats=phase_stats_text,
    )
    
    try:
        response = llm.invoke([HumanMessage(content=prompt_text)])
        return response.content
    except Exception as e:
        logger.error(f"Error generating insights: {e}")
        return "Unable to generate insights at this time."


# =================================================================
# MATCH STATISTICS ENDPOINTS
# =================================================================

@app.get("/match-stats", response_model=MatchStatsWithInsightsResponse)
async def match_stats_endpoint():
    """
    GET /match-stats
    
    Returns comprehensive IPL match statistics including average scores,
    phase-wise breakdown, and LLM-generated insights.
    
    No query parameters required.
    """
    try:
        logger.info("Match stats request received")
        
        # Get all statistics
        stats = get_all_stats()
        
        # Convert to response models
        match_stats = MatchScoreResponse(**stats["match_stats"])
        phase_stats = [PhaseScoresResponse(**ps) for ps in stats["phase_stats"]]
        
        # Generate insights
        insights = _generate_stats_insights(stats["match_stats"], stats["phase_stats"])
        
        response = MatchStatsWithInsightsResponse(
            data_source=stats["data_source"],
            match_stats=match_stats,
            phase_stats=phase_stats,
            llm_insights=insights,
            timestamp=datetime.utcnow(),
        )
        
        logger.info("Match stats retrieved successfully")
        return response
        
    except Exception as e:
        logger.error(f"Error in match stats endpoint: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Error retrieving stats: {str(e)}")


class VenueStatsResponse(BaseModel):
    """Venue-specific statistics response."""
    venue: str
    match_count: int
    match_stats: MatchScoreResponse
    phase_stats: list[PhaseScoresResponse]
    llm_insights: str
    timestamp: datetime


@app.get("/venue-stats", response_model=VenueStatsResponse)
async def venue_stats_endpoint(venue: str):
    """
    GET /venue-stats?venue=<venue_name>
    
    Returns statistics for a specific venue including average scores
    and phase-wise breakdown with LLM insights.
    
    Query params:
      - venue (required): e.g., 'Chinnaswamy', 'Wankhede', 'Delhi'
    """
    try:
        logger.info(f"Venue stats request for: {venue}")
        
        # Get venue-specific stats
        stats = calculate_stats_by_venue(venue)
        
        # Convert to response models
        match_stats = MatchScoreResponse(**stats["match_stats"])
        phase_stats = [PhaseScoresResponse(**ps) for ps in stats["phase_stats"]]
        
        # Generate insights
        insights = _generate_stats_insights(stats["match_stats"], stats["phase_stats"])
        
        response = VenueStatsResponse(
            venue=stats["venue"],
            match_count=stats["match_count"],
            match_stats=match_stats,
            phase_stats=phase_stats,
            llm_insights=insights,
            timestamp=datetime.utcnow(),
        )
        
        logger.info(f"Venue stats retrieved for {venue}")
        return response
        
    except ValueError as e:
        logger.warning(f"Validation error: {e}")
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Error in venue stats endpoint: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Error retrieving venue stats: {str(e)}")


# =================================================================
# STARTUP
# =================================================================

if __name__ == "__main__":
    import uvicorn
    
    logger.info("=" * 60)
    logger.info("Starting IPL Cricket Fantasy Analyst API")
    logger.info("=" * 60)
    logger.info(f"Host: {API_HOST}")
    logger.info(f"Port: {API_PORT}")
    logger.info(f"Debug: {DEBUG_MODE}")
    logger.info(f"LLM Model: {LLM_MODEL}")
    logger.info("=" * 60)
    
    uvicorn.run(
        app,
        host=API_HOST,
        port=API_PORT,
        log_level="info" if not DEBUG_MODE else "debug",
        reload=DEBUG_MODE,
    )