CREATE TABLE IF NOT EXISTS entities(scope_id TEXT,entity_id TEXT,type TEXT,name TEXT,aliases TEXT DEFAULT '[]',PRIMARY KEY(scope_id,entity_id));
CREATE TABLE IF NOT EXISTS turns(scope_id TEXT,dia_id TEXT,session_id TEXT,speaker_id TEXT,recorded_at TEXT,text TEXT,state TEXT,error TEXT,PRIMARY KEY(scope_id,dia_id),FOREIGN KEY(scope_id,speaker_id) REFERENCES entities);
CREATE TABLE IF NOT EXISTS facts(scope_id TEXT,fact_id TEXT,subject_id TEXT,relation TEXT,object TEXT,polarity INTEGER,valid_from TEXT,valid_to TEXT,status TEXT,PRIMARY KEY(scope_id,fact_id),FOREIGN KEY(scope_id,subject_id) REFERENCES entities,FOREIGN KEY(scope_id,object) REFERENCES entities);
CREATE TABLE IF NOT EXISTS episodes(scope_id TEXT,episode_id TEXT,event_type TEXT,event_time TEXT,time_text TEXT,location_id TEXT,detail TEXT,PRIMARY KEY(scope_id,episode_id),FOREIGN KEY(scope_id,location_id) REFERENCES entities);
CREATE TABLE IF NOT EXISTS participants(scope_id TEXT,episode_id TEXT,entity_id TEXT,role TEXT,PRIMARY KEY(scope_id,episode_id,entity_id),FOREIGN KEY(scope_id,episode_id) REFERENCES episodes,FOREIGN KEY(scope_id,entity_id) REFERENCES entities);
CREATE TABLE IF NOT EXISTS evidence(scope_id TEXT,memory_type TEXT,memory_id TEXT,dia_id TEXT,quote TEXT,PRIMARY KEY(scope_id,memory_type,memory_id,dia_id),FOREIGN KEY(scope_id,dia_id) REFERENCES turns);
CREATE TRIGGER IF NOT EXISTS check_source BEFORE INSERT ON evidence
WHEN NOT ((NEW.memory_type='fact' AND EXISTS(SELECT 1 FROM facts WHERE scope_id=NEW.scope_id AND fact_id=NEW.memory_id))
OR (NEW.memory_type='episode' AND EXISTS(SELECT 1 FROM episodes WHERE scope_id=NEW.scope_id AND episode_id=NEW.memory_id)))
BEGIN SELECT RAISE(ABORT,'invalid memory'); END;
CREATE INDEX IF NOT EXISTS active ON facts(scope_id,subject_id,relation,status);
CREATE INDEX IF NOT EXISTS provenance ON evidence(scope_id,dia_id);
