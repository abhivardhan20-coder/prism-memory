from __future__ import annotations
import re,sqlite3,time,math
from collections import defaultdict
from datetime import datetime,timezone
from prism_memory.beliefs.engine import project
from prism_memory.ledger.episodes import episodes,canonical
from prism_memory.inference.engine import infer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def terms(q):return list(dict.fromkeys(re.findall(r'\w+',q.lower())))
def bm25(query,docs):
    if not docs or not terms(query):return []
    # Only already-authorized documents are indexed here; no global-corpus leakage.
    db=sqlite3.connect(':memory:');db.execute('CREATE VIRTUAL TABLE f USING fts5(id UNINDEXED,body)');db.executemany('INSERT INTO f VALUES(?,?)',[(d['id'],d['text']) for d in docs]);q=' OR '.join('"'+x+'"' for x in terms(query));rows=db.execute('SELECT id,bm25(f) FROM f WHERE f MATCH ? ORDER BY bm25(f),id',(q,)).fetchall();db.close();return [r[0] for r in rows]
def lexical_vector(query,docs):
    if not docs:return []
    try:
        matrix=TfidfVectorizer(ngram_range=(1,2),token_pattern=r'(?u)\b\w+\b').fit_transform([d['text'] for d in docs]+[query]);scores=cosine_similarity(matrix[-1],matrix[:-1]).ravel()
        return [docs[i]['id'] for i in sorted(range(len(docs)),key=lambda i:(-scores[i],docs[i]['id'])) if scores[i]>0]
    except ValueError:return []
def dense_rank(query,docs,model):
    if not docs:return []
    vectors=model.encode([query]+[d['text'] for d in docs],normalize_embeddings=True);scores=vectors[1:]@vectors[0];return [docs[i]['id'] for i in sorted(range(len(docs)),key=lambda i:(-scores[i],docs[i]['id']))]
def fuse(channels,weights):
    scores=defaultdict(float)
    for name,ids in channels.items():
        for rank,id in enumerate(ids,1):scores[id]+=weights.get(name,0)/(60+rank)
    return scores
def rank(query,docs,mode='hybrid',context=None,model=None,reranker=None):
    if not docs:return [],{}
    context=context or {}; channels={};weights={}
    if mode in ('bm25','hybrid','prism','last_write'):channels['keyword']=bm25(query,docs);weights['keyword']=1.0
    if mode in ('dense','hybrid','prism'):
        channels['dense' if model else 'lexical_tfidf']=dense_rank(query,docs,model) if model else lexical_vector(query,docs);weights['dense' if model else 'lexical_tfidf']=1.0
    if mode=='prism':
        matched={d['id'] for d in docs if set(terms(query))&set(terms(d['text']))}
        channels['temporal']=[d['id'] for d in sorted(docs,key=lambda d:(d.get('time') or '',d['id']),reverse=True) if d['id'] in matched];weights['temporal']=.8 if any(w in terms(query) for w in ('current','latest','now','past','before')) else .15
        channels['context']=[d['id'] for d in docs if d['id'] in matched and context and all(context.get(k)==v for k,v in d.get('context',{}).items())];weights['context']=1.2 if context else 0
    scores=fuse(channels,weights);by={d['id']:d for d in docs}
    ids=sorted(scores,key=lambda i:(-scores[i],i))
    if reranker and ids:
        top=ids[:20];r=reranker.predict([(query,by[i]['text']) for i in top]);ids=sorted(top,key=lambda i: -float(r[top.index(i)]))+ids[20:]
    return [by[i] for i in ids],{'channels':channels,'weights':weights,'rrf':dict(scores),'backend':'bge' if model else 'tfidf_lexical_fallback'}
# Interactive queries deliberately ignore boilerplate and split structured predicates.
# The frozen offline benchmark and legacy retrieval defaults remain unchanged.
_STOP = set("a an and are as at be based by can could did do does for from had has have how i in infer is it its me memory memories about of on or our please provide should that the their them there these they this to user user's was were what when where which who will with would you your yes no true false unknown relevant evidence information context situation preference preferences behavior behaviour behavioral behavioural data current latest now past before".split())
def workbench_terms(text):
    words = re.findall(r"[^\W_]+", str(text).casefold(), flags=re.UNICODE)
    stems = []
    for word in words:
        if word in _STOP:
            continue
        if len(word) > 4 and word.endswith("ies"):
            word = word[:-3] + "y"
        elif len(word) > 5 and word.endswith("ing"):
            word = word[:-3]
        elif len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
            word = word[:-1]
        if word not in _STOP:
            stems.append(word)
    return stems

def retrieve(store,p,q,*,strict=False,predicates=None,source_event_id=None,situation_terms=None):
    start=time.perf_counter();ctx=q.context
    if q.as_of or q.recorded_as_of:
        events=store.get_events(q.user_id,p.scopes,p.sensitivities,q.recorded_as_of);bs,_,_=project(episodes(events),q.as_of)
    else:bs=store.scoped('beliefs',q.user_id,p.scopes,p.sensitivities)
    allowed=[]; contested=[]
    for b in bs:
        # Current consent / rejection gates also apply to historical views.
        if q.as_of or q.recorded_as_of:
            live=store.lookup('beliefs',b['id'],q.user_id,p.scopes,p.sensitivities)
            if not live or live['approval_status']=='rejected':continue
            if live['approval_status']=='pending' and not p.owner:continue
        if b['memory_type']=='working' and b['valid_from']:
            if (datetime.now(timezone.utc)-datetime.fromisoformat(b['valid_from'])).total_seconds()>7200:continue
        # Review blockers must not disappear when the owner hides candidate
        # cards. Use the same authorization, lifecycle and condition gates.
        if strict and source_event_id is None and p.owner and b['epistemic_status']=='contested' and b['approval_status']!='rejected':
            if all(ctx.get(k)==v for k,v in b['context_scope'].items()):
                contested.append(b)
        if b['epistemic_status']=='active' and b['approval_status']=='approved' or q.include_candidates and p.owner and b['epistemic_status'] in ('candidate','contested') and b['approval_status']!='rejected':
            if ctx and any(k in ctx and ctx[k]!=v for k,v in b['context_scope'].items()):continue
            # Workbench decision retrieval (automatic or explicit query) requires
            # every condition to match. Historical/exploratory legacy retrieval
            # and the current-event receipt retain their original behavior.
            if strict and source_event_id is None and any(ctx.get(k)!=v for k,v in b['context_scope'].items()):continue
            allowed.append(b)
    # Keep authorization and lifecycle filtering above all relevance filters.
    visible={b['id']:b for b in allowed}
    if predicates is not None:
        allowed=[b for b in allowed if b['predicate'] in predicates]
    if source_event_id is not None:
        # Use ledger provenance, not similarity, to identify the submitted event's memories.
        source_ids={e['id'] for e in store.scoped('evidence',q.user_id,p.scopes,p.sensitivities)
                    if source_event_id in e['source_event_ids']}
        allowed=[b for b in allowed if source_ids.intersection(b['evidence_ids'])]
    docs=[{'id':b['id'],'text':b['statement']+' '+b['memory_type']+' '+str(b['context_scope']),'time':b['valid_from'],'context':b['context_scope'],'belief':b} for b in allowed]
    query=q.query
    if strict:
        query=' '.join(workbench_terms(query))
        for d in docs:
            b=d['belief']
            d['text']=' '.join(workbench_terms(b['predicate']+' '+str(b['value'])+' '+' '.join(b['context_scope'].values())))
        if predicates is None and source_event_id is None:
            tokens=set(query.split())
            docs=[d for d in docs if tokens.intersection(d['text'].split())]
    if situation_terms is not None:
        # Match the event topic, not merely a common place, contact or context label.
        docs=[d for d in docs if set(situation_terms).intersection(workbench_terms(d['belief']['predicate']+' '+str(d['belief']['value'])))]
    if source_event_id is not None:
        ranked=sorted(docs,key=lambda d:(d['belief']['predicate'],d['id']))
        trace={'backend':'source_event_provenance','source_event_id':source_event_id}
    elif predicates is not None and not query:
        ranked=sorted(docs,key=lambda d:(d['belief']['predicate'],d['id']))
        trace={'backend':'exact_predicate'}
    else:
        ranked,trace=rank(query,docs,'prism',ctx)
    if strict:
        trace.update({'query_mode':'source_event' if source_event_id is not None else ('snapshot_predicates' if predicates is not None else ('snapshot_situation' if situation_terms is not None else 'custom_relevance')),'effective_terms':query.split(),'eligible_matches':len(docs),**({'situation_terms':sorted(situation_terms)} if situation_terms is not None else {})})
    out=[]
    for d in ranked[:q.k]:
        b=d['belief'];ev=[]
        for eid in b['evidence_ids']:
            r=store.lookup('evidence',eid,q.user_id,p.scopes,p.sensitivities)
            if r:ev.append(r)
        if len(ev)!=len(b['evidence_ids']):continue
        # Exceptions reference only accessible beliefs; preserve their polarity and scope.
        b=dict(b);b['exceptions']=[e for e in b['exceptions'] if e['memory_id'] in visible]
        b['reference']=b['id'];b['type']=b['memory_type'];b['status']=b['epistemic_status'];b['evidence_summary']=[{'reference':x['id'],'episode_id':x['episode_id'],'source':x['source_class'],'polarity':x['polarity'],'quality':x['quality'],'observed_at':x['observed_at'],**({'source_event_ids':x['source_event_ids']} if strict and p.owner else {})} for x in ev];out.append(b)
    relevant_ids={d['id'] for d in docs} if strict else None
    if strict and source_event_id is None:
        def relevant(b):
            if predicates is not None and b['predicate'] not in predicates:return False
            topic=set(workbench_terms(b['predicate']+' '+str(b['value'])))
            if situation_terms is not None and not topic.intersection(situation_terms):return False
            tokens=topic.union(workbench_terms(' '.join(b['context_scope'].values())))
            return predicates is not None or bool(tokens.intersection(query.split()))
        conflicts=[{'memory_id':b['id'],'predicate':b['predicate'],'kind':'contested_belief'}
                   for b in contested if relevant(b)]
        # Opposite assertions of exactly the same structured proposition
        # can coexist across authorized scopes. Detect them before Top K.
        # Do not assume arbitrary different values/predicates are exclusive.
        propositions=defaultdict(list)
        for d in docs:
            b=d['belief']
            if b['epistemic_status']=='active' and b['approval_status']=='approved':
                propositions[(b['predicate'],canonical(b['value']),b['memory_type'])].append(b)
        for group in propositions.values():
            if {b['asserted_polarity'] for b in group}=={-1,1}:
                conflicts.extend({'memory_id':b['id'],'predicate':b['predicate'],'kind':'opposing_assertions'} for b in group)
        conflicts=sorted({(c['memory_id'],c['kind']):c for c in conflicts}.values(),
                         key=lambda c:(c['memory_id'],c['kind']))
    else:
        conflicts=[{'memory_id':b['id'],'predicate':b['predicate']} for b in bs
                   if b['epistemic_status']=='contested' and b['approval_status']!='rejected' and p.owner
                   and (relevant_ids is None or b['id'] in relevant_ids)]
    return {'schema_version':'1.0','memories':out,'policies':store.policies(q.user_id,p.scopes),'conflicts':conflicts,'missing_information':[] if out else ['No eligible relevant memory found'],'inferences':infer(out),'authorization':'not_determined_by_memory','latency_ms':(time.perf_counter()-start)*1000,'retrieval_trace':trace}
