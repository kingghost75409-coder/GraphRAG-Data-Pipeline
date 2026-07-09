import os
from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from query.graphrag_query import graphrag_query

app = FastAPI(title="GraphRAG Query Interface")

app.mount("/static", StaticFiles(directory="static"), name="static")

templates = Jinja2Templates(directory="templates")

@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse(request, "index.html", {"answer": None, "question": None})

@app.post("/ask", response_class=HTMLResponse)
def ask(request: Request, question: str = Form(...)):
    answer = graphrag_query(question)
    return templates.TemplateResponse(
        request,
        "index.html",
        {"answer": answer, "question": question},
    )
