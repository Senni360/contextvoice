"""Selection invariants that prevent cohort contamination or inflated counts."""
import importlib.util
import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace


spec = importlib.util.spec_from_file_location('t3_eval_s2', Path(__file__).parents[2] / 'scripts/context_t3_eval_s2.py')
evaluation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluation)


def test_original_excerpt_preserves_source_and_avoids_credentials():
    source = 'Please use `HTTPClient.ts` with Claude and keep the original casing for this change.'
    assert evaluation.original_excerpt(source,['HTTPClient.ts','Claude']) == source
    unsafe = 'Please use https://example.test/?token=private-value for this change in Claude right now.'
    assert evaluation.original_excerpt(unsafe,['Claude']) == ''
    labels = evaluation.reference_labels(evaluation.T3Message('user',source))
    assert {'HTTPClient.ts','Claude'} <= set(labels)


def test_seeded_sampling_spreads_distinct_messages_across_threads():
    rows = [(f'thread-{i}',f'message-{i}-{j}') for i in range(8) for j in range(4)]
    chosen = evaluation.balanced_sample(rows,16,73)
    assert chosen == evaluation.balanced_sample(rows,16,73)
    assert len({row[1] for row in chosen}) == 16
    assert len({row[0] for row in chosen}) == 8
    settings = [evaluation.audio_settings(i,73) for i in range(48)]
    assert {r['condition'] for r in settings} == {'clean','rate','noise'}
    assert all(15 <= r['snr_db'] <= 25 for r in settings)
    assert {r['speed'] for r in settings if r['condition']=='rate'} == {.85,1.15}


def test_native_provenance_and_complete_strict_prior_context(tmp_path):
    db_path = tmp_path / 'statev2.sqlite'
    db = sqlite3.connect(db_path)
    db.executescript('''
      CREATE TABLE orchestration_v2_projection_threads(thread_id TEXT PRIMARY KEY, project_id TEXT, deleted_at TEXT, updated_at TEXT, payload_json TEXT);
      CREATE INDEX project_updated ON orchestration_v2_projection_threads(project_id,updated_at);
      CREATE TABLE orchestration_v2_projection_messages(message_id TEXT PRIMARY KEY,thread_id TEXT,role TEXT,streaming INTEGER,created_at TEXT,payload_json TEXT);
      CREATE INDEX thread_created ON orchestration_v2_projection_messages(thread_id,created_at,message_id);
    ''')
    for tid,creator,parent in [('native','user',None),('agent','agent',None),('child','user','native')]:
        db.execute('INSERT INTO orchestration_v2_projection_threads VALUES(?,?,?,?,?)',(tid,'project',None,'2026-01-01',json.dumps({'createdBy':creator,'lineage':{'parentThreadId':parent}})))
    references = []
    for i in range(24):
        role = 'assistant' if i%2 else 'user'
        text = f'We should keep HTTPClient{i} and Claude in the implementation with the expected behavior.'
        references.append(text)
        payload = {'text':text,'createdBy':'user' if role=='user' else 'agent'}
        db.execute('INSERT INTO orchestration_v2_projection_messages VALUES(?,?,?,?,?,?)',(f'm-{i:03}','native',role,0,f'2026-01-01T00:{i:02}:00Z',json.dumps(payload)))
    for i,notification in enumerate((None,{'source':'task'})):
        created = ('2026-01-01T00:21:30Z','2026-01-01T00:20:30Z')[i]
        db.execute('INSERT INTO orchestration_v2_projection_messages VALUES(?,?,?,?,?,?)',(f'report-{i}','native','user',0,created,json.dumps({'createdBy':'agent','notification':notification,'text':'A synthetic agent report mentioning Whisper and Claude should never be used as a reference.'})))
    for mid,text,created in [('oversized','x'*64001,'2026-01-01T00:23:30Z'),('later','Please keep LaterClient and Claude in the implementation and preserve the behavior.','2026-01-01T00:24:00Z')]:
        db.execute('INSERT INTO orchestration_v2_projection_messages VALUES(?,?,?,?,?,?)',(mid,'native','user',0,created,json.dumps({'createdBy':'user','text':text})))
    db.commit(); db.close()
    metadata = tmp_path/'metadata.json'
    metadata.write_text(json.dumps([{'projectId':'project'}]))
    candidates,plans,counts = evaluation.native_candidates(SimpleNamespace(db=db_path,metadata=metadata),'2027-01-01')
    assert len(candidates)==12
    assert set(counts)=={'native'}
    last = candidates[-1]
    assert last[1].message_id=='m-022'
    assert [m.message_id for m in last[3]]==[f'm-{i:03}' for i in range(2,22)]
    assert all(m.text==references[i] for i,m in zip(range(2,22),last[3]))
    assert not any(m.message_id==last[1].message_id for m in last[3])
    assert 'HTTPClient22' in last[-1]  # Missing prior context stays in denominator.
    assert any('SEARCH ' in p for p in plans)
