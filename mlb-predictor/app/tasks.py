from app.core.celery_app import celery
from app.core.database import SessionLocal
from app.services.batter_service import ingest_batter_stats
from app.services.pitcher_service import ingest_pitcher_stats


@celery.task(bind=True, name="tasks.ingest_player")
def ingest_player_task(self, mlbam_id: int, name: str, position: str, start_date: str, end_date: str) -> dict:
    db = SessionLocal()
    try:
        if position == "B":
            rows = ingest_batter_stats(db, mlbam_id, name, start_date, end_date)
        else:
            rows = ingest_pitcher_stats(db, mlbam_id, name, start_date, end_date)
        return {"mlbam_id": mlbam_id, "name": name, "position": position, "rows_inserted": rows}
    except Exception as exc:
        raise self.retry(exc=exc, countdown=10, max_retries=3)
    finally:
        db.close()
