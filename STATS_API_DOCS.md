# IPL Match Statistics Service - API Documentation

## Overview

The IPL Match Statistics Service provides comprehensive cricket analytics using data from `IPL_results.csv`. This service calculates aggregate statistics including first/second innings averages, phase-wise scores, and generates LLM-powered insights for strategic analysis.

## Architecture

### Service Components

1. **stats_service.py** - Core statistics calculation module
   - Loads and processes IPL_results.csv
   - Calculates match score statistics
   - Computes phase-wise breakdowns
   - Provides venue and team-specific analytics

2. **main.py** - FastAPI endpoints
   - Exposes statistics endpoints
   - Integrates LLM for narrative generation
   - Handles request validation and error management

## Endpoints

### 1. Overall Match Statistics
**Endpoint:** `GET /match-stats`

Returns comprehensive IPL-wide statistics including average scores, phase-wise breakdown, and LLM-generated insights.

**Query Parameters:** None (optional)

**Response Structure:**
```json
{
  "data_source": "IPL_results.csv",
  "match_stats": {
    "avg_first_innings_score": 166.87,
    "avg_second_innings_score": 153.31,
    "highest_first_innings": 287,
    "lowest_first_innings": 62,
    "highest_second_innings": 262,
    "lowest_second_innings": 2,
    "total_matches": 1142,
    "avg_score_differential": 16.14
  },
  "phase_stats": [
    {
      "phase": "Powerplay",
      "avg_score": 46.85,
      "highest_score": 125,
      "lowest_score": 15,
      "avg_runs_per_over": 7.81
    },
    {
      "phase": "Middle Overs",
      "avg_score": 78.34,
      "highest_score": 155,
      "lowest_score": 0,
      "avg_runs_per_over": 8.7
    },
    {
      "phase": "Death Overs",
      "avg_score": 41.68,
      "highest_score": 89,
      "lowest_score": 0,
      "avg_runs_per_over": 8.34
    }
  ],
  "llm_insights": "Comprehensive analysis of scoring patterns, phase strategies, and fantasy cricket insights...",
  "timestamp": "2026-04-27T13:34:26.820865"
}
```

**Use Case:** Get IPL-wide trends to understand overall match dynamics

---

### 2. Venue-Specific Statistics
**Endpoint:** `GET /venue-stats`

Returns statistics for a specific venue including averages and phase-wise breakdown.

**Query Parameters:**
- `venue` (required) - Venue name or alias
  - Examples: `chinnaswamy`, `mumbai`, `delhi`, `kolkata`, `hyderabad`, etc.

**Example Request:**
```bash
GET /venue-stats?venue=chinnaswamy
```

**Response Structure:**
```json
{
  "venue": "M Chinnaswamy Stadium, Bengaluru",
  "match_count": 95,
  "match_stats": {
    "avg_first_innings_score": 172.35,
    "avg_second_innings_score": 155.42,
    "highest_first_innings": 287,
    "lowest_first_innings": 62,
    "highest_second_innings": 262,
    "lowest_second_innings": 2,
    "total_matches": 95,
    "avg_score_differential": 20.0
  },
  "phase_stats": [...],
  "llm_insights": "Venue-specific analysis of pitch behavior, scoring trends, and tactical insights...",
  "timestamp": "2026-04-27T13:34:42.170377"
}
```

**Supported Venues:**
- Chinnaswamy, Mumbai, Delhi, Kolkata, Chennai, Rajiv Gandhi (Hyderabad)
- Jaipur, Mohali, Dharamsala, Guwahati, Lucknow, Visakhapatnam, etc.

**Use Case:** Understand venue-specific scoring patterns for team preparation

---

### 3. Team-Specific Statistics
**Endpoint:** `GET /team-stats`

Returns team-specific batting statistics for when they bat first and chase.

**Query Parameters:**
- `team` (required) - Team name or partial name
  - Examples: `mumbai`, `rcb`, `csk`, `gt`, `kkrits`, `delhi`, `punjab`, etc.

**Example Request:**
```bash
GET /team-stats?team=mumbai
```

**Response Structure:**
```json
{
  "team": "Mumbai Indians",
  "total_matches": 273,
  "first_innings_avg": 168.17,
  "first_innings_highest": 235,
  "first_innings_lowest": 67,
  "second_innings_avg": 153.67,
  "second_innings_highest": 247,
  "second_innings_lowest": 66,
  "llm_insights": "Team composition analysis, strengths/weaknesses, and strategic recommendations...",
  "timestamp": "2026-04-27T13:34:53.815675"
}
```

**Use Case:** Analyze team's batting approach and performance in different scenarios

---

## Calculated Metrics

### Match Score Statistics
- **avg_first_innings_score** - Average score when batting first
- **avg_second_innings_score** - Average score when chasing
- **highest/lowest_first_innings** - Max/min first innings scores
- **highest/lowest_second_innings** - Max/min second innings scores
- **avg_score_differential** - Average run difference between innings
- **total_matches** - Number of matches analyzed

### Phase-wise Statistics
Phases are defined as:
- **Powerplay** - Overs 1-6 (6 overs)
- **Middle Overs** - Overs 7-15 (9 overs)
- **Death Overs** - Overs 16-20 (5 overs)

For each phase:
- **avg_score** - Average runs scored
- **highest_score** - Maximum runs in a phase
- **lowest_score** - Minimum runs in a phase
- **avg_runs_per_over** - Average runs per over

---

## LLM-Generated Insights

Each endpoint generates contextual analysis using the Groq LLM with the following structure:

1. **[C1] Overall Scoring Landscape**
   - Average scores and differentials
   - Score ranges and competitiveness
   - What this reveals about match nature

2. **[C2] Phase-wise Scoring Breakdown**
   - Individual phase analysis
   - Comparative aggressive/conservative metrics
   - Strategic implications

3. **[C3] Key Insights for Fantasy Cricket**
   - Which phases offer best opportunities
   - Scoring benchmarks
   - Chase progression patterns

4. **[C4] Strategic Patterns**
   - Anomalies and surprises
   - Team strategy recommendations
   - Outcome predictability

---

## Usage Examples

### Example 1: Global IPL Insights
```bash
curl -X GET "http://localhost:8000/match-stats"
```

### Example 2: Chinnaswamy Stadium Analysis
```bash
curl -X GET "http://localhost:8000/venue-stats?venue=chinnaswamy"
```

### Example 3: Mumbai Indians Performance
```bash
curl -X GET "http://localhost:8000/team-stats?team=mumbai"
```

### Example 4: Wankhede Stadium Stats (Mumbai)
```bash
curl -X GET "http://localhost:8000/venue-stats?venue=wankhede"
```

---

## Data Source

**File:** `data/IPL_results.csv`

**Key Columns Used:**
- `First_Innings_Score` - Score when batting first
- `Second_Innings_Score` - Score when chasing
- `Powerplay_Scores` - Runs in overs 1-6
- `Middle_Overs_Scores` - Runs in overs 7-15
- `Death_Overs_Scores` - Runs in overs 16-20
- `Venue` - Match venue
- `Teams` - Participating teams

**Data Range:** 1,142 IPL matches across multiple seasons

---

## Error Handling

### Venue Not Found
```json
{
  "detail": "Venue 'xyz' not found. Try one of: Chinnaswamy, Mumbai..."
}
```
**Status Code:** 400

### Team Not Found
```json
{
  "detail": "No matches found for team: xyz"
}
```
**Status Code:** 400

### Server Error
```json
{
  "detail": "Error retrieving stats: [error message]"
}
```
**Status Code:** 500

---

## Performance Notes

1. **Response Times:** 2-5 seconds (includes LLM processing)
2. **Data Freshness:** Based on complete IPL_results.csv
3. **Cache:** No caching implemented (calculates on-demand)
4. **Concurrency:** Supports multiple simultaneous requests

---

## Integration with Other Endpoints

This service complements the existing IPL analysis endpoints:

- **`/analyze`** - LLM-powered fantasy team analysis by venue
- **`/phase-wise-stats`** - Top 5 batters/bowlers by phase
- **`/match-stats`** - Overall match statistics (NEW)
- **`/venue-stats`** - Venue-specific statistics (NEW)
- **`/team-stats`** - Team performance analysis (NEW)

---

## Future Enhancements

- Caching for frequently requested data
- Time-series analysis (season-wise trends)
- Head-to-head venue matchups
- Win probability calculations based on scores
- Historical vs current season comparison
