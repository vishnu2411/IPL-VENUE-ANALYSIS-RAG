"""
IPL Match Statistics Service
Calculates aggregated statistics from IPL_results.csv
"""

import pandas as pd
import os
from typing import Dict, Any, List
from dataclasses import dataclass, asdict

# Load IPL results data
IPL_RESULTS_CSV = "data/IPL_results.csv"

@dataclass
class MatchScoreStats:
    """Overall match score statistics."""
    avg_first_innings_score: float
    avg_second_innings_score: float
    highest_first_innings: int
    lowest_first_innings: int
    highest_second_innings: int
    lowest_second_innings: int
    total_matches: int
    avg_score_differential: float


@dataclass
class PhaseWiseStats:
    """Phase-wise average scores."""
    phase: str
    avg_score: float
    highest_score: int
    lowest_score: int
    total_overs: int
    avg_runs_per_over: float


def load_results_data() -> pd.DataFrame:
    """Load and prepare IPL results data."""
    if not os.path.exists(IPL_RESULTS_CSV):
        raise FileNotFoundError(f"Data file not found: {IPL_RESULTS_CSV}")
    
    df = pd.read_csv(IPL_RESULTS_CSV)
    
    # Clean numeric columns
    for col in ["First_Innings_Score", "Second_Innings_Score", 
                "Powerplay_Scores", "Middle_Overs_Scores", "Death_Overs_Scores"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    
    # Drop rows with missing values in critical columns
    df = df.dropna(subset=[
        "First_Innings_Score", "Second_Innings_Score",
        "Powerplay_Scores", "Middle_Overs_Scores", "Death_Overs_Scores"
    ])
    
    return df


def calculate_match_score_stats(df: pd.DataFrame | None = None) -> MatchScoreStats:
    """
    Calculate overall match score statistics.
    
    Returns:
        MatchScoreStats with comprehensive score metrics
    """
    if df is None:
        df = load_results_data()
    
    first_inns = df["First_Innings_Score"]
    second_inns = df["Second_Innings_Score"]
    
    # Calculate differentials
    differentials = (first_inns - second_inns).abs()
    
    return MatchScoreStats(
        avg_first_innings_score=round(first_inns.mean(), 2),
        avg_second_innings_score=round(second_inns.mean(), 2),
        highest_first_innings=int(first_inns.max()),
        lowest_first_innings=int(first_inns.min()),
        highest_second_innings=int(second_inns.max()),
        lowest_second_innings=int(second_inns.min()),
        total_matches=len(df),
        avg_score_differential=round(differentials.mean(), 2),
    )


def calculate_phase_wise_stats(df: pd.DataFrame | None = None) -> List[PhaseWiseStats]:
    """
    Calculate phase-wise average scores.
    
    Returns:
        List of PhaseWiseStats for Powerplay, Middle, and Death phases
    """
    if df is None:
        df = load_results_data()
    
    phases = [
        ("Powerplay", "Powerplay_Scores"),
        ("Middle Overs", "Middle_Overs_Scores"),
        ("Death Overs", "Death_Overs_Scores"),
    ]
    
    results = []
    for phase_name, col_name in phases:
        phase_scores = df[col_name]
        
        # Estimate overs: Powerplay = 6, Middle = 9, Death = 5
        overs_per_phase = {"Powerplay": 6, "Middle Overs": 9, "Death Overs": 5}
        total_overs = len(df) * overs_per_phase[phase_name]
        
        stats = PhaseWiseStats(
            phase=phase_name,
            avg_score=round(phase_scores.mean(), 2),
            highest_score=int(phase_scores.max()),
            lowest_score=int(phase_scores.min()),
            total_overs=total_overs,
            avg_runs_per_over=round(phase_scores.mean() / overs_per_phase[phase_name], 2),
        )
        results.append(stats)
    
    return results


def calculate_stats_by_venue(venue: str, df: pd.DataFrame | None = None) -> Dict[str, Any]:
    """
    Calculate statistics for a specific venue.
    
    Args:
        venue: Venue name
        df: Optional DataFrame
        
    Returns:
        Dict with match stats and phase stats for the venue
    """
    if df is None:
        df = load_results_data()
    
    venue_df = df[df["Venue"].str.contains(venue, case=False, na=False)]
    
    if venue_df.empty:
        raise ValueError(f"No matches found for venue: {venue}")
    
    match_stats = calculate_match_score_stats(venue_df)
    phase_stats = calculate_phase_wise_stats(venue_df)
    
    return {
        "venue": venue,
        "match_count": len(venue_df),
        "match_stats": asdict(match_stats),
        "phase_stats": [asdict(ps) for ps in phase_stats],
    }


def calculate_stats_by_team(team: str, df: pd.DataFrame | None = None) -> Dict[str, Any]:
    """
    Calculate statistics for a specific team (when they bat first or second).
    
    Args:
        team: Team name
        df: Optional DataFrame
        
    Returns:
        Dict with team performance statistics
    """
    if df is None:
        df = load_results_data()
    
    # Filter matches where team appears
    team_df = df[df["Teams"].str.contains(team, case=False, na=False)]
    
    if team_df.empty:
        raise ValueError(f"No matches found for team: {team}")
    
    first_inns_scores = []
    second_inns_scores = []
    
    for _, row in team_df.iterrows():
        teams = row["Teams"].split(" vs ")
        if team.lower() in teams[0].lower():
            # Team batted first
            first_inns_scores.append(row["First_Innings_Score"])
        elif team.lower() in teams[1].lower():
            # Team batted second
            second_inns_scores.append(row["Second_Innings_Score"])
    
    return {
        "team": team,
        "total_matches": len(team_df),
        "first_innings_avg": round(sum(first_inns_scores) / len(first_inns_scores), 2) if first_inns_scores else 0,
        "first_innings_highest": max(first_inns_scores) if first_inns_scores else 0,
        "first_innings_lowest": min(first_inns_scores) if first_inns_scores else 0,
        "second_innings_avg": round(sum(second_inns_scores) / len(second_inns_scores), 2) if second_inns_scores else 0,
        "second_innings_highest": max(second_inns_scores) if second_inns_scores else 0,
        "second_innings_lowest": min(second_inns_scores) if second_inns_scores else 0,
    }


def get_all_stats() -> Dict[str, Any]:
    """
    Get complete IPL statistics across all matches.
    
    Returns:
        Dict with overall match stats and phase stats
    """
    df = load_results_data()
    
    return {
        "data_source": "IPL_results.csv",
        "match_stats": asdict(calculate_match_score_stats(df)),
        "phase_stats": [asdict(ps) for ps in calculate_phase_wise_stats(df)],
    }


if __name__ == "__main__":
    # Test
    stats = get_all_stats()
    print("Overall Statistics:")
    print(f"Total Matches: {stats['match_stats']['total_matches']}")
    print(f"Avg 1st Innings: {stats['match_stats']['avg_first_innings_score']}")
    print(f"Avg 2nd Innings: {stats['match_stats']['avg_second_innings_score']}")
    print("\nPhase-wise Stats:")
    for phase in stats["phase_stats"]:
        print(f"{phase['phase']}: Avg {phase['avg_score']} ({phase['avg_runs_per_over']} RPO)")
