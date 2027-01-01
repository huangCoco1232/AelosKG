from dataclasses import dataclass
from typing import Protocol, Dict, Any, List, Optional

@dataclass
class WriteResult:
    graph: str
    episode_iri: str
    inserted: int
    deleted: int
    upsert_type: str  # "INSERT" | "UPDATE"

class KGStore(Protocol):
    def upsert_episode(self, episode_jsonld: Dict[str, Any]) -> WriteResult: ...
    def insert_stable_fact(self, triples: List[tuple]) -> int: ...
    def ensure_views(self, person_id: str, *, window_days: int = 14, top_k: int = 5, last_n: int = 3) -> None: ...
    def run_shacl(self, shapes_ttl_path: str, target_graph_iri: Optional[str] = None) -> List[Dict[str, Any]]: ...
    # Read APIs
    def get_recent_topics(self, person_id: str, W: int, k: int) -> List[Dict[str, Any]]: ...
    def get_memory_anchor(self, person_id: str, place_qid: str, season: Optional[str] = None) -> Optional[Dict[str, Any]]: ...
    def get_activity_ideas(self, person_id: str, season_now: Optional[str], k: int) -> List[Dict[str, Any]]: ...

   
    def upsert_person_profile(
        self,
        person_id: str,
        *,
        birth_date: Optional[str] = None,
        home_qid: Optional[str] = None,
        works_as: Optional[str] = None,
        living_situation: Optional[str] = None,
        has_pet: Optional[bool] = None,
        favorite_season: Optional[str] = None,
    ) -> int: ...

    def get_person_profile(self, person_id: str) -> Dict[str, Any]: ...
