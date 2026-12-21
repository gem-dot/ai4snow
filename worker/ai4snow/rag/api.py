"""Optional loopback retrieval server. Run with uvicorn rag.api:app."""
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from .retrieve import local

app = FastAPI(title="AI4Snow local retrieval")


class Query(BaseModel):
    model_config = ConfigDict(extra='forbid', str_strip_whitespace=True)
    query: str = Field(min_length=1, max_length=3000)
    system: Literal['auto', 'CASI', 'JSBA'] = 'auto'
    k: int = Field(default=3, ge=1, le=5)
    mode: Literal['hybrid', 'bm25'] = 'bm25'
    level: Literal['unknown', 'beginner', 'intermediate', 'advanced'] = 'unknown'
    discipline: Literal['unknown', 'snowboard', 'alpine_ski'] = 'unknown'


def index():
    try:
        return local()
    except (OSError, KeyError, ValueError, TypeError) as exc:
        raise HTTPException(503, '索引不可用，请运行 python3 -m rag.build') from exc


@app.get('/health')
def health():
    engine = index()
    return {'counts': engine.meta['counts'], 'collections': engine.meta.get('collections', {}),
            'dense': engine.dense}


@app.post('/retrieve')
def retrieve(request: Query):
    return index().search(**request.model_dump())
