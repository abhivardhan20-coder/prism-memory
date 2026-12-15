"""The only provisional external JSON mapping; no official field names asserted."""
from pathlib import Path
import yaml
from prism_memory.schema.models import Observation
ROOT=Path(__file__).resolve().parents[3]
def adapt(payload:dict, mapping=None):
    if not isinstance(payload,dict):raise ValueError('handoff must be a JSON object')
    mapping=mapping or yaml.safe_load((ROOT/'configs/worklet1_mapping.yaml').read_text(encoding='utf-8'))['mapping']
    data={}
    for target,source in mapping.items():
        value=payload
        try:
            for key in source.split('.'): value=value[key]
        except (KeyError,TypeError): continue
        data[target]=value
    data['channel']='perception'
    # Ephemeral biometric identity and transcript statements are never trusted claims.
    claims=data.get('claims',[])
    context=data.get('context',{})
    if not isinstance(claims,list) or any(not isinstance(c,dict) for c in claims):raise ValueError('claims must be an array of objects')
    if not isinstance(context,dict):raise ValueError('context must be an object')
    for c in claims:
        if c.get('source_class') not in ('user_action','sensor_context','ambient_speech','llm_inferred'): raise ValueError('untrusted source')
        if c.get('memory_type')=='policy': raise ValueError('policy requires authenticated user')
        counterpart=context.get('counterpart')
        if c.get('memory_type')=='relationship' and not (c.get('source_class')=='user_action' and isinstance(counterpart,str) and counterpart.startswith('contact:')): raise ValueError('relationship requires contact reference')
        predicate=c.get('predicate')
        if not isinstance(predicate,str):raise ValueError('claim predicate must be a string')
        if predicate.lower() in ('emotion','mood','sad','face_identity','identity','face_track_id'): raise ValueError('weak or ephemeral signal cannot become fact')
    return Observation.model_validate(data)
