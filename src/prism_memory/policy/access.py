from dataclasses import dataclass
import os,json,hmac

@dataclass(frozen=True)
class Principal:
    user_id:str
    scopes:tuple[str,...]
    sensitivities:tuple[str,...]
    role:str
    def can_user(self,user):
        try:return isinstance(user,str) and hmac.compare_digest(self.user_id.encode('utf-8'),user.encode('utf-8'))
        except UnicodeError:return False
    def can_write(self,scope,sensitivity):return scope in self.scopes and sensitivity in self.sensitivities
    @property
    def owner(self):return self.role=='owner'

def authenticate(token):
    # Fail closed on malformed configuration or a non-ASCII bearer credential.
    # Never print the token or environment configuration.
    if not isinstance(token,str) or not token or len(token)>4096 or not token.isascii() or not token.isprintable():
        return None
    try:
        config=json.loads(os.environ.get('PRISM_CLIENT_TOKENS','{}'))
    except (ValueError,TypeError):
        return None
    if not isinstance(config,dict):return None
    for key,val in config.items():
        if not isinstance(key,str) or not key.isascii() or not hmac.compare_digest(key,token):continue
        if not isinstance(val,dict):return None
        user=val.get('user_id');role=val.get('role');scopes=val.get('scopes');sensitivities=val.get('sensitivities')
        if not isinstance(user,str) or not user or role not in ('owner','reader','perception'):return None
        if not isinstance(scopes,list) or not isinstance(sensitivities,list):return None
        if not all(isinstance(x,str) and x for x in scopes+sensitivities):return None
        return Principal(user,tuple(scopes),tuple(sensitivities),role)
    return None
