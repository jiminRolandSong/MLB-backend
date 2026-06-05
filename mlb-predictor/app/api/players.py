import pandas as pd
from collections import defaultdict
from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session
from app.core.database import get_db
from app.models.player import Player
from app.models.batter import BatterStat
from app.models.pitcher import PitcherStat
from app.schemas.player import PlayerResponse, IngestRequest, IngestResponse
from app.schemas.batter import BatterStatResponse
from app.schemas.pitcher import PitcherStatResponse
from app.services.batter_service import ingest_batter_stats
from app.services.pitcher_service import ingest_pitcher_stats
from app.services.gemini_service import predict_player as gemini_predict_player

router = APIRouter(prefix="/players", tags=["players"])


def _resolve_player_position(player: Player, db: Session, position: str | None = None) -> str:
    if position is None:
        return player.position
    if position not in ("B", "P"):
        raise HTTPException(status_code=422, detail="position must be 'B' or 'P'")
    if player.position != position:
        player.position = position
        db.commit()
        db.refresh(player)
    return position


@router.get("/list")
def list_players(db: Session = Depends(get_db)):
    """Return all players stored in the DB."""
    players = db.query(Player).order_by(Player.name).all()
    return [
        {"mlbam_id": p.mlbam_id, "name": p.name, "team": p.team, "position": p.position}
        for p in players
    ]


@router.get("/ingest/task/{task_id}")
def get_ingest_task(task_id: str):
    from celery.result import AsyncResult
    from app.core.celery_app import celery
    result = AsyncResult(task_id, app=celery)
    response = {"task_id": task_id, "status": result.status}
    if result.successful():
        response["result"] = result.result
    elif result.failed():
        response["error"] = str(result.result)
    return response


@router.get("/search")
def search_player(last: str = Query(..., min_length=1), first: str = Query(default="")):
    from pybaseball import playerid_lookup
    df = playerid_lookup(last, first or None, fuzzy=True)
    results = []
    for _, row in df.iterrows():
        if not pd.notna(row.get("key_mlbam")):
            continue
        last_year = int(row["mlb_played_last"]) if pd.notna(row.get("mlb_played_last")) else 0
        if last_year < 2020:
            continue
        results.append({
            "mlbam_id": int(row["key_mlbam"]),
            "name": f"{str(row['name_first']).title()} {str(row['name_last']).title()}",
            "mlb_played_last": last_year,
        })
    return results


@router.get("/{mlbam_id}/season-stats")
def get_season_stats(
    mlbam_id: int,
    position: str | None = Query(default=None),
    db: Session = Depends(get_db),
):
    """Compute season-level stats from statcast data stored in DB."""
    player = db.query(Player).filter(Player.mlbam_id == mlbam_id).first()
    if not player:
        raise HTTPException(status_code=404, detail="Player not found")
    player_position = _resolve_player_position(player, db, position)

    # Get data date range
    if player_position == "B":
        dates = db.query(BatterStat.game_date).filter(BatterStat.player_mlbam_id == mlbam_id).all()
    else:
        dates = db.query(PitcherStat.game_date).filter(PitcherStat.player_mlbam_id == mlbam_id).all()
    all_dates = [d[0] for d in dates if d[0]]
    data_from = str(min(all_dates)) if all_dates else None
    data_through = str(max(all_dates)) if all_dates else None

    if player_position == "B":
        rows = db.query(BatterStat).filter(BatterStat.player_mlbam_id == mlbam_id).all()
        if not rows:
            return {"player": PlayerResponse.model_validate(player), "season_stats": []}

        # Group by game_date year → season
        by_season: dict = defaultdict(lambda: {
            "PA": 0, "AB": 0, "H": 0, "HR": 0, "2B": 0, "3B": 0,
            "BB": 0, "SO": 0, "HBP": 0,
            "woba_vals": [], "launch_speeds": [],
        })
        for r in rows:
            yr = r.game_date.year if r.game_date else 0
            s = by_season[yr]
            ev = r.events
            if ev in ("single", "double", "triple", "home_run",
                       "field_out", "strikeout", "walk", "hit_by_pitch",
                       "grounded_into_double_play", "force_out",
                       "sac_fly", "sac_bunt", "fielders_choice",
                       "fielders_choice_out", "double_play", "triple_play"):
                s["PA"] += 1
                if ev not in ("walk", "hit_by_pitch", "sac_fly", "sac_bunt", "intent_walk"):
                    s["AB"] += 1
                if ev == "single":
                    s["H"] += 1
                elif ev == "double":
                    s["H"] += 1; s["2B"] += 1
                elif ev == "triple":
                    s["H"] += 1; s["3B"] += 1
                elif ev == "home_run":
                    s["H"] += 1; s["HR"] += 1
                elif ev == "strikeout":
                    s["SO"] += 1
                elif ev == "walk":
                    s["BB"] += 1
                elif ev == "hit_by_pitch":
                    s["HBP"] += 1
            elif ev in ("walk", "intent_walk"):
                s["PA"] += 1; s["BB"] += 1
            if r.woba_value is not None:
                s["woba_vals"].append(r.woba_value)
            if r.launch_speed is not None:
                s["launch_speeds"].append(r.launch_speed)

        season_stats = []
        for yr in sorted(by_season.keys(), reverse=True):
            s = by_season[yr]
            ab = s["AB"] or 1
            pa = s["PA"] or 1
            avg = round(s["H"] / ab, 3) if ab else 0
            obp_num = s["H"] + s["BB"] + s["HBP"]
            obp_den = pa
            obp = round(obp_num / obp_den, 3) if obp_den else 0
            slg = round((s["H"] - s["2B"] - s["3B"] - s["HR"] + 2*s["2B"] + 3*s["3B"] + 4*s["HR"]) / ab, 3) if ab else 0
            season_stats.append({
                "season": yr,
                "PA": s["PA"], "AB": s["AB"], "H": s["H"],
                "HR": s["HR"], "2B": s["2B"], "3B": s["3B"],
                "BB": s["BB"], "SO": s["SO"],
                "AVG": f"{avg:.3f}", "OBP": f"{obp:.3f}", "SLG": f"{slg:.3f}",
                "OPS": f"{obp + slg:.3f}",
                "wOBA": f"{sum(s['woba_vals'])/len(s['woba_vals']):.3f}" if s["woba_vals"] else "—",
                "AvgEV": f"{sum(s['launch_speeds'])/len(s['launch_speeds']):.1f}" if s["launch_speeds"] else "—",
            })
        return {
            "player": PlayerResponse.model_validate(player),
            "season_stats": season_stats,
            "data_from": data_from,
            "data_through": data_through,
        }

    else:  # Pitcher
        rows = db.query(PitcherStat).filter(PitcherStat.player_mlbam_id == mlbam_id).all()
        if not rows:
            return {"player": PlayerResponse.model_validate(player), "season_stats": [], "data_from": None, "data_through": None}

        by_season: dict = defaultdict(lambda: {
            "pitches": 0,
            "speeds": [], "spins": [],
            "pitch_types": defaultdict(int),
        })
        for r in rows:
            yr = r.game_date.year if r.game_date else 0
            s = by_season[yr]
            s["pitches"] += 1
            pt = r.pitch_type or "UNK"
            s["pitch_types"][pt] += 1
            if r.release_speed is not None:
                s["speeds"].append(r.release_speed)
            if r.spin_rate is not None:
                s["spins"].append(r.spin_rate)

        season_stats = []
        for yr in sorted(by_season.keys(), reverse=True):
            s = by_season[yr]
            total = s["pitches"] or 1
            top_pitch = max(s["pitch_types"], key=s["pitch_types"].get) if s["pitch_types"] else "—"
            season_stats.append({
                "season": yr,
                "Pitches": s["pitches"],
                "AvgVelo": f"{sum(s['speeds'])/len(s['speeds']):.1f}" if s["speeds"] else "—",
                "AvgSpin": f"{sum(s['spins'])/len(s['spins']):.0f}" if s["spins"] else "—",
                "PrimaryPitch": top_pitch,
                "PitchMix": {pt: f"{cnt/total*100:.1f}%" for pt, cnt in sorted(s["pitch_types"].items(), key=lambda x: -x[1])},
            })
        return {
            "player": PlayerResponse.model_validate(player),
            "season_stats": season_stats,
            "data_from": data_from,
            "data_through": data_through,
        }


@router.get("/{mlbam_id}/stats")
def get_player_stats(
    mlbam_id: int,
    position: str | None = Query(default=None),
    db: Session = Depends(get_db),
):
    player = db.query(Player).filter(Player.mlbam_id == mlbam_id).first()
    if not player:
        raise HTTPException(status_code=404, detail="Player not found")
    player_position = _resolve_player_position(player, db, position)

    if player_position == "B":
        total = db.query(BatterStat)\
            .filter(BatterStat.player_mlbam_id == mlbam_id)\
            .count()
        stats = db.query(BatterStat)\
            .filter(BatterStat.player_mlbam_id == mlbam_id)\
            .order_by(BatterStat.game_date.desc())\
            .limit(100)\
            .all()
        return {
            "player": PlayerResponse.model_validate(player),
            "stats": [BatterStatResponse.model_validate(s) for s in stats],
            "total": total,
            "displayed": len(stats),
            "sample_unit": "pitches seen",
            "sample_limit": 100,
        }
    else:
        total = db.query(PitcherStat)\
            .filter(PitcherStat.player_mlbam_id == mlbam_id)\
            .count()
        stats = db.query(PitcherStat)\
            .filter(PitcherStat.player_mlbam_id == mlbam_id)\
            .order_by(PitcherStat.game_date.desc())\
            .limit(100)\
            .all()
        return {
            "player": PlayerResponse.model_validate(player),
            "stats": [PitcherStatResponse.model_validate(s) for s in stats],
            "total": total,
            "displayed": len(stats),
            "sample_unit": "pitches thrown",
            "sample_limit": 100,
        }


@router.post("/ingest", response_model=IngestResponse)
def ingest_player(body: IngestRequest, db: Session = Depends(get_db)):
    if body.position not in ("B", "P"):
        raise HTTPException(status_code=422, detail="position must be 'B' or 'P'")

    if body.position == "B":
        rows = ingest_batter_stats(db, body.mlbam_id, body.name, body.start_date, body.end_date)
    else:
        rows = ingest_pitcher_stats(db, body.mlbam_id, body.name, body.start_date, body.end_date)

    return IngestResponse(
        mlbam_id=body.mlbam_id,
        name=body.name,
        position=body.position,
        rows_inserted=rows,
    )


@router.post("/ingest/async")
def ingest_player_async(body: IngestRequest):
    if body.position not in ("B", "P"):
        raise HTTPException(status_code=422, detail="position must be 'B' or 'P'")

    from app.tasks import ingest_player_task
    task = ingest_player_task.delay(
        body.mlbam_id, body.name, body.position, body.start_date, body.end_date
    )
    return {"task_id": task.id, "status": "queued"}


@router.get("/{mlbam_id}/predict")
def predict_player(
    mlbam_id: int,
    position: str | None = Query(default=None),
    db: Session = Depends(get_db),
):
    player = db.query(Player).filter(Player.mlbam_id == mlbam_id).first()
    if not player:
        raise HTTPException(status_code=404, detail="Player not found")
    player_position = _resolve_player_position(player, db, position)

    if player_position == "B":
        stats = db.query(BatterStat)\
            .filter(BatterStat.player_mlbam_id == mlbam_id)\
            .order_by(BatterStat.game_date.desc())\
            .limit(500)\
            .all()
    else:
        stats = db.query(PitcherStat)\
            .filter(PitcherStat.player_mlbam_id == mlbam_id)\
            .order_by(PitcherStat.game_date.desc())\
            .limit(500)\
            .all()

    if not stats:
        raise HTTPException(status_code=404, detail="No stats found. Run /players/ingest first.")

    prediction = gemini_predict_player(player, stats)
    sample_unit = "pitches seen" if player_position == "B" else "pitches thrown"
    return {
        "player": PlayerResponse.model_validate(player),
        "prediction": prediction,
        "sample_size": len(stats),
        "sample_unit": sample_unit,
        "sample_limit": 500,
    }
