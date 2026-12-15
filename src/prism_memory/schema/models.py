from __future__ import annotations
from datetime import datetime, timezone, timedelta
import json
from typing import Literal, Any
from pydantic import BaseModel, Field, ConfigDict, field_validator, model_validator

MEMORY_TYPES = Literal['episodic','semantic','spatial','preference','behavioural','procedural','routine','relationship','value','world_belief','decision','policy','working']
SOURCE = Literal['user_correction','explicit_user','user_action','sensor_context','ambient_speech','llm_inferred']
class Strict(BaseModel):
    model_config = ConfigDict(extra='forbid',allow_inf_nan=False)
class Claim(Strict):
    predicate: str = Field(min_length=1,max_length=160)
    value: Any
    memory_type: MEMORY_TYPES = 'behavioural'
    polarity: Literal[-1,1] = 1
    source_class: SOURCE = 'sensor_context'
    quality: float | None = Field(default=None,ge=0,le=1)
    quote: str | None = None
    supersede: bool = False
    @field_validator('value')
    @classmethod
    def valid_value(cls,v):
        try:json.dumps(v,allow_nan=False,ensure_ascii=False).encode('utf-8')
        except (ValueError,TypeError,UnicodeError,RecursionError):
            raise ValueError('claim value must contain finite, valid JSON') from None
        return v
    @field_validator('predicate')
    @classmethod
    def predicate_safe(cls,v):
        if not v.strip() or any(x in v for x in ('\x00','\n','\r')): raise ValueError('invalid predicate')
        return v
class Observation(Strict):
    event_id: str = Field(min_length=1,max_length=200)
    user_id: str = Field(min_length=1,max_length=100)
    recording_id: str = Field(min_length=1,max_length=200)
    media_start_s: float = Field(ge=0,allow_inf_nan=False)
    duration_s: float = Field(gt=0,le=30)
    recording_start: datetime | None = None
    activity: str = 'unknown'
    place: str = 'unknown'
    context: dict[str,str] = Field(default_factory=dict)
    signals: dict[str,Any] = Field(default_factory=dict)
    unavailable: dict[str,str] = Field(default_factory=dict)
    quality: float | None = Field(default=None,ge=0,le=1)
    claims: list[Claim] = Field(default_factory=list)
    text: str = ''
    raw_reference: str | None = None
    consent_scope: str = 'general'
    sensitivity: Literal['general','private','sensitive'] = 'general'
    consent: bool = False
    channel: Literal['perception','authenticated_user'] = 'perception'
    @field_validator('recording_start')
    @classmethod
    def aware(cls,v):
        if v is not None and v.tzinfo is None: raise ValueError('wall clock must include timezone')
        return v
    @model_validator(mode='after')
    def missing(self):
        if self.recording_start is not None:
            try:self.recording_start+timedelta(seconds=self.media_start_s+self.duration_s)
            except (OverflowError,ValueError):raise ValueError('media window exceeds representable wall clock') from None
        try:
            json.dumps([self.signals,[c.value for c in self.claims]],allow_nan=False,ensure_ascii=False).encode('utf-8')
        except (ValueError,TypeError,UnicodeError,RecursionError):
            raise ValueError('signals and claim values must contain finite, valid JSON') from None
        for k in self.unavailable: self.signals[k] = None
        if self.unavailable and self.quality is not None: self.quality=min(self.quality,.67)
        if not self.recording_start:
            for k in ('part_of_day','weekday','day_of_week','time_of_day'): self.context.pop(k,None)
        if self.channel=='perception':
            for c in self.claims:
                if c.source_class in ('explicit_user','user_correction') or c.memory_type=='policy': raise ValueError('perception cannot create authenticated statements or policy')
        return self
class Message(Strict):
    user_id: str = Field(min_length=1,max_length=100)
    event_id: str = Field(min_length=1,max_length=200)
    text: str = Field(min_length=1,max_length=16000)
    occurred_at: datetime
    claims: list[Claim] = Field(default_factory=list,max_length=50)
    consent: bool = False
    consent_scope: str = 'general'
    sensitivity: Literal['general','private','sensitive'] = 'general'
class Query(Strict):
    user_id: str
    query: str = Field(max_length=4000)
    k: int = Field(default=5,ge=1,le=50)
    as_of: datetime | None = None
    recorded_as_of: datetime | None = None
    context: dict[str,str] = Field(default_factory=dict)
    include_candidates: bool = False
    @field_validator('as_of','recorded_as_of')
    @classmethod
    def aware_time(cls,v):
        if v is not None and v.tzinfo is None:raise ValueError('timestamp must include timezone')
        return v
class Feedback(Strict):
    user_id: str = Field(min_length=1,max_length=100)
    memory_id: str = Field(min_length=1,max_length=200)
    action: Literal['confirm','correct','reject']
    value: Any = None
    event_id: str
    occurred_at: datetime
class Approval(Strict):
    user_id: str
    approve: bool
class Policy(Strict):
    user_id: str
    policy_id: str
    text: str = Field(min_length=1,max_length=5000)
    scope: str = 'general'
