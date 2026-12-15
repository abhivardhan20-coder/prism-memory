from __future__ import annotations
import sqlite3,json,threading
from datetime import datetime,timezone
from pathlib import Path
from functools import wraps
from prism_memory.schema.models import Observation
from prism_memory.ledger.episodes import episodes,canonical,digest
from prism_memory.beliefs.engine import project

def now():return datetime.now(timezone.utc).isoformat()
def encode(x):return canonical(x)

def apply_approval(b, approved):
    if approved is not None and b['epistemic_status'] not in ('retracted','expired','superseded'):
        b['approval_status']='approved' if approved else 'rejected'
        if approved and b['epistemic_status']=='candidate':
            b['epistemic_status']='active'

class PriorObservationView:
    """Read-only projection of events preceding an observation in ledger insertion order.

    Reconstruct instead of storing duplicate memory text or evidence. Frozen
    approval flags cannot be retroactively promoted by a later review.
    """
    def __init__(self, store, user, scopes, sensitivities, rows, approvals):
        self.store=store; self.user=user
        obs=[Observation.model_validate_json(r['payload']) for r in rows]
        recorded={r['event_id']:r['recorded_at'] for r in rows}
        eps=episodes(obs); bs,_,_=project(eps)
        evidence={e['id']:e for ep in eps for e in ep['evidence']}
        self.data={'episodes':{e['id']:e for e in eps},'evidence':evidence,'beliefs':{}}
        for b in bs:
            b['recorded_at']=max((recorded[eid] for eid in b['evidence_ids']
                for eid in evidence[eid]['source_event_ids']),default=None)
            apply_approval(b,approvals.get(b['id']))
            # A historical snapshot must not revive a presently rejected,
            # erased, retracted, expired, or superseded belief. The live
            # memory is only a validity gate; never take its updated scores.
            live=store.lookup('beliefs',b['id'],user,scopes,sensitivities)
            if not live or live['approval_status']=='rejected' or live['epistemic_status'] in ('retracted','expired','superseded'):
                continue
            if b['epistemic_status']=='active' and b['approval_status']=='approved' and (
                    live['epistemic_status']!='active' or live['approval_status']!='approved'):
                continue
            if live.get('asserted_polarity')!=b.get('asserted_polarity') or live.get('context_scope')!=b.get('context_scope'):
                continue
            self.data['beliefs'][b['id']]=b

    def scoped(self, table, user, scopes, sensitivities):
        if user!=self.user:return []
        return [x for x in self.data[table].values()
                if x.get('scope',x.get('consent_scope')) in scopes and x.get('sensitivity') in sensitivities]

    def lookup(self, table, id, user, scopes, sensitivities):
        x=self.data[table].get(id)
        if x and user==self.user and x.get('scope',x.get('consent_scope')) in scopes and x.get('sensitivity') in sensitivities:
            return x
        return None

    def policies(self,user,scopes):
        # Policy is deliberately a separate current authority, not a frozen belief.
        return self.store.policies(user,scopes)

def serialized(fn):
    """All operations on the shared SQLite connection use the same RLock."""
    @wraps(fn)
    def wrapped(self,*args,**kwargs):
        with self.lock:
            return fn(self,*args,**kwargs)
    return wrapped

class Store:
    def __init__(self,path):
        self.path=str(path);self.lock=threading.RLock();self.db=sqlite3.connect(self.path,check_same_thread=False);self.db.row_factory=sqlite3.Row
        self._revisions={}
        self.db.executescript('''PRAGMA journal_mode=WAL; PRAGMA foreign_keys=ON; PRAGMA secure_delete=ON;
        CREATE TABLE IF NOT EXISTS events(user_id TEXT,event_id TEXT,scope TEXT,sensitivity TEXT,recorded_at TEXT,payload TEXT,PRIMARY KEY(user_id,event_id));
        CREATE TABLE IF NOT EXISTS idempotency(user_id TEXT,key TEXT,hash TEXT,PRIMARY KEY(user_id,key));
        CREATE TABLE IF NOT EXISTS workbench_prior_basis(user_id TEXT,event_id TEXT,approvals TEXT NOT NULL,
            PRIMARY KEY(user_id,event_id), FOREIGN KEY(user_id,event_id) REFERENCES events(user_id,event_id) ON DELETE CASCADE);
        CREATE TABLE IF NOT EXISTS episodes(id TEXT PRIMARY KEY,user_id TEXT,scope TEXT,sensitivity TEXT,payload TEXT);
        CREATE TABLE IF NOT EXISTS evidence(id TEXT PRIMARY KEY,user_id TEXT,scope TEXT,sensitivity TEXT,payload TEXT);
        CREATE TABLE IF NOT EXISTS beliefs(id TEXT PRIMARY KEY,user_id TEXT,scope TEXT,sensitivity TEXT,status TEXT,approval TEXT,payload TEXT);
        CREATE VIRTUAL TABLE IF NOT EXISTS search USING fts5(id UNINDEXED,user_id UNINDEXED,scope UNINDEXED,sensitivity UNINDEXED,text);
        CREATE TABLE IF NOT EXISTS approvals(user_id TEXT,id TEXT,approved INTEGER,PRIMARY KEY(user_id,id));
        CREATE TABLE IF NOT EXISTS policies(user_id TEXT,id TEXT,scope TEXT,text TEXT,PRIMARY KEY(user_id,id));
        CREATE TABLE IF NOT EXISTS audit(id INTEGER PRIMARY KEY,user_id TEXT,correlation TEXT,at TEXT,action TEXT,payload TEXT);
        CREATE TABLE IF NOT EXISTS questions(user_id TEXT,scope TEXT,sensitivity TEXT,payload TEXT);
        CREATE TABLE IF NOT EXISTS erased_events(user_id TEXT,event_hash TEXT,PRIMARY KEY(user_id,event_hash));
        CREATE TABLE IF NOT EXISTS tombstones(user_id TEXT,id TEXT,erased_at TEXT,PRIMARY KEY(user_id,id));
        CREATE TABLE IF NOT EXISTS outbox(id TEXT PRIMARY KEY,user_id TEXT,action TEXT);
        CREATE TABLE IF NOT EXISTS quarantine(id TEXT PRIMARY KEY,user_id TEXT,scope TEXT,reason TEXT);
        CREATE INDEX IF NOT EXISTS events_user ON events(user_id,scope,sensitivity);
        CREATE INDEX IF NOT EXISTS beliefs_user ON beliefs(user_id,scope,sensitivity,status,approval);''')
        self.db.commit()
    @serialized
    def close(self):self.db.close()
    @serialized
    def revision(self,user):return self._revisions.get(user,0)
    def _changed(self,user):self._revisions[user]=self._revisions.get(user,0)+1
    def log(self,user,correlation,action,payload):self.db.execute('INSERT INTO audit(user_id,correlation,at,action,payload) VALUES(?,?,?,?,?)',(user,correlation,now(),action,encode(payload)))
    def _write(self,o,key):
        payload=encode(o.model_dump(mode='json')); h=digest(payload)
        if self.db.execute('SELECT 1 FROM erased_events WHERE user_id=? AND event_hash=?',(o.user_id,digest(o.event_id))).fetchone():raise PermissionError('erased event cannot be replayed')
        old=self.db.execute('SELECT hash FROM idempotency WHERE user_id=? AND key=?',(o.user_id,key)).fetchone()
        if old:
            if old[0]!=h:raise ValueError('idempotency key reused with different payload')
            return False
        existing=self.db.execute('SELECT payload FROM events WHERE user_id=? AND event_id=?',(o.user_id,o.event_id)).fetchone()
        if existing and existing[0]!=payload:raise ValueError('event ID reused with different payload')
        self.db.execute('INSERT INTO idempotency VALUES(?,?,?)',(o.user_id,key,h))
        if existing:return False
        self.db.execute('INSERT INTO events VALUES(?,?,?,?,?,?)',(o.user_id,o.event_id,o.consent_scope,o.sensitivity,now(),payload));return True
    def ingest(self,obs,key,correlation='local',*,capture_prior_basis=False):
        if not obs.consent:raise PermissionError('consent required')
        with self.lock,self.db:
            # Store only approval metadata, in the same transaction as the event.
            # The immutable event's rowid defines the exclusive prior cutoff.
            approvals={r['id']:bool(r['approved']) for r in self.db.execute(
                'SELECT id,approved FROM approvals WHERE user_id=?',(obs.user_id,))} if capture_prior_basis else None
            changed=self._write(obs,key)
            if changed:
                if capture_prior_basis:
                    self.db.execute('INSERT INTO workbench_prior_basis VALUES(?,?,?)',
                                    (obs.user_id,obs.event_id,encode(approvals)))
                self.rebuild(obs.user_id);self.log(obs.user_id,correlation,'INGEST',{'event_id':obs.event_id})
        return changed

    def prior_observation_view(self,user,event_id,scopes,sensitivities):
        """Return a bounded, authorized prior projection, or None if no basis exists."""
        with self.lock:
            target=self.db.execute('SELECT rowid,scope,sensitivity FROM events WHERE user_id=? AND event_id=?',
                                   (user,event_id)).fetchone()
            if not target or target['scope'] not in scopes or target['sensitivity'] not in sensitivities:
                return None
            basis=self.db.execute('SELECT approvals FROM workbench_prior_basis WHERE user_id=? AND event_id=?',
                                  (user,event_id)).fetchone()
            if not basis:return None
            if not scopes or not sensitivities:return None
            sql=('SELECT event_id,recorded_at,payload FROM events WHERE user_id=? AND rowid<? AND scope IN ('+
                 ','.join('?' for _ in scopes)+') AND sensitivity IN ('+','.join('?' for _ in sensitivities)+') ORDER BY rowid')
            rows=self.db.execute(sql,[user,target['rowid'],*scopes,*sensitivities]).fetchall()
            return PriorObservationView(self,user,scopes,sensitivities,rows,json.loads(basis['approvals']))
    def batch(self,observations):
        users=set()
        with self.lock,self.db:
            for o in observations:
                if not o.consent:continue
                if self._write(o,o.event_id):users.add(o.user_id)
            for u in sorted(users):self.rebuild(u)
    @serialized
    def get_events(self,user,scopes=None,sensitivities=None,recorded_as_of=None):
        cond=['user_id=?'];args=[user]
        for col,vals in [('scope',scopes),('sensitivity',sensitivities)]:
            if vals is not None:
                if not vals:return []
                cond.append(col+' IN ('+','.join('?' for _ in vals)+')');args.extend(vals)
        if recorded_as_of:cond.append('recorded_at<=?');args.append(recorded_as_of.astimezone(timezone.utc).isoformat())
        return [Observation.model_validate_json(r[0]) for r in self.db.execute('SELECT payload FROM events WHERE '+' AND '.join(cond),args)]
    @serialized
    def rebuild(self,user):
        eps=episodes(self.get_events(user));bs,qs,au=project(eps)
        for table in ('episodes','evidence','beliefs','search','questions','outbox'):self.db.execute(f'DELETE FROM {table} WHERE user_id=?',(user,))
        for ep in eps:
            self.db.execute('INSERT INTO episodes VALUES(?,?,?,?,?)',(ep['id'],user,ep['scope'],ep['sensitivity'],encode(ep)))
            for e in ep['evidence']:self.db.execute('INSERT INTO evidence VALUES(?,?,?,?,?)',(e['id'],user,ep['scope'],ep['sensitivity'],encode(e)))
        timestamps={r['event_id']:r['recorded_at'] for r in self.db.execute('SELECT event_id,recorded_at FROM events WHERE user_id=?',(user,))}
        evmap={e['id']:e for ep in eps for e in ep['evidence']}
        for b in bs:
            times=[timestamps[eid] for e in b['evidence_ids'] for eid in evmap[e]['source_event_ids'] if eid in timestamps];b['recorded_at']=max(times,default=None)
            appr=self.db.execute('SELECT approved FROM approvals WHERE user_id=? AND id=?',(user,b['id'])).fetchone()
            apply_approval(b,bool(appr[0]) if appr else None)
            self.db.execute('INSERT INTO beliefs VALUES(?,?,?,?,?,?,?)',(b['id'],user,b['scope'],b['sensitivity'],b['epistemic_status'],b['approval_status'],encode(b)))
            self.db.execute('INSERT INTO search VALUES(?,?,?,?,?)',(b['id'],user,b['scope'],b['sensitivity'],b['statement']+' '+encode(b['context_scope'])))
            self.db.execute('INSERT INTO outbox VALUES(?,?,?)',(b['id'],user,'upsert'))
        for q in qs:self.db.execute('INSERT INTO questions VALUES(?,?,?,?)',(user,q['scope'],q['sensitivity'],encode(q)))
        for a in au:self.log(user,'projection','DECIDE',a)
        self._changed(user)
    @serialized
    def scoped(self,table,user,scopes,sensitivities,extra='',args=()):
        if table not in ('beliefs','episodes','evidence','questions'):raise ValueError('invalid table')
        if not scopes or not sensitivities:return []
        where='user_id=? AND scope IN ('+','.join('?' for _ in scopes)+') AND sensitivity IN ('+','.join('?' for _ in sensitivities)+')'
        return [json.loads(r[0]) for r in self.db.execute(f'SELECT payload FROM {table} WHERE {where} '+extra,[user,*scopes,*sensitivities,*args])]
    @serialized
    def lookup(self,table,id,user,scopes,sensitivities):
        rows=self.scoped(table,user,scopes,sensitivities,'AND id=?',(id,));return rows[0] if rows else None
    def approve(self,user,id,approved):
        with self.lock,self.db:
            row=self.db.execute('SELECT status FROM beliefs WHERE user_id=? AND id=?',(user,id)).fetchone()
            if not row or row['status'] not in ('active','candidate','contested'):
                raise ValueError('Only current beliefs can be reviewed')
            if approved and row['status']=='contested':
                raise ValueError('Resolve contested evidence before approval')
            self.db.execute('INSERT OR REPLACE INTO approvals VALUES(?,?,?)',(user,id,int(approved)));self.rebuild(user)
    @serialized
    def erase(self,user,b):
        # Erase the original supporting event content as well as derived projection, indexes and audit payloads.
        # Entire source events are removed conservatively; this may remove other facts from those events.
        with self.lock,self.db:
            evidence=self.scoped('evidence',user,[b['scope']],[b['sensitivity']])
            ids=set(b['evidence_ids'])
            targets=[e for e in evidence if e['id'] in ids]
            events={eid for e in targets for eid in e['source_event_ids']}
            episode_ids={e['episode_id'] for e in targets}
            # A weaker claim can be suppressed by the strongest claim in an
            # episode. Remove every matching contributing source window so
            # an erased assertion cannot reappear after the next rebuild.
            windows={eid for ep in self.scoped('episodes',user,[b['scope']],[b['sensitivity']])
                     if ep['id'] in episode_ids for eid in ep['event_ids']}
            for o in self.get_events(user,[b['scope']],[b['sensitivity']]):
                if o.event_id in windows and any(c.predicate==b['predicate'] and
                        canonical(c.value)==canonical(b['value']) and c.memory_type==b['memory_type']
                        for c in o.claims):
                    events.add(o.event_id)
            for eid in events:
                self.db.execute('INSERT OR IGNORE INTO erased_events VALUES(?,?)',(user,digest(eid)))
                self.db.execute('DELETE FROM events WHERE user_id=? AND event_id=?',(user,eid))
            # Hash-only idempotency records are intentionally retained to block replays. No content is stored there.
            # Purge historical approval snapshots on erasure; fail closed for
            # outstanding observation retries rather than reconstruct erased context.
            self.db.execute('DELETE FROM workbench_prior_basis WHERE user_id=?',(user,))
            self.db.execute('DELETE FROM audit WHERE user_id=?',(user,));self.db.execute('DELETE FROM approvals WHERE user_id=? AND id=?',(user,b['id']));self.db.execute('INSERT OR IGNORE INTO tombstones VALUES(?,?,?)',(user,b['id'],now()));self.rebuild(user)
        self.db.execute('PRAGMA wal_checkpoint(TRUNCATE)')
    def policy_put(self,p):
        with self.lock,self.db:
            self.db.execute('INSERT OR REPLACE INTO policies VALUES(?,?,?,?)',(p.user_id,p.policy_id,p.scope,p.text))
            self._changed(p.user_id)
    @serialized
    def policies(self,user,scopes):
        if not scopes:return []
        return [dict(r) for r in self.db.execute('SELECT id,scope,text FROM policies WHERE user_id=? AND scope IN ('+','.join('?' for _ in scopes)+')',[user,*scopes])]
