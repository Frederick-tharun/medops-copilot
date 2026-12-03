import os
import secrets
import threading
from uuid import uuid4

from flask import Flask, abort, redirect, render_template, request, session, url_for
from langgraph.types import Command
from workflow import HISTORY, build_graph


def create_app(database="requests.sqlite"):
    app = Flask(__name__)
    app.secret_key = secrets.token_bytes(32)
    graph = build_graph(database)
    lock = threading.Lock()

    @app.get("/")
    def index():
        session.setdefault("csrf", secrets.token_urlsafe())
        run = session.get("run")
        state = graph.get_state({"configurable": {"thread_id": run}}).values if run else {}
        return render_template("desk.html", history=HISTORY, state=state, run=run)

    @app.post("/review")
    def update():
        if not session.get("csrf") or request.form.get("csrf") != session["csrf"]:
            abort(403)
        choice = request.form.get("choice")
        with lock:
            if choice == "draft":
                event = request.form.get("event")
                if event not in {row[0] for row in HISTORY}:
                    abort(400)
                run = uuid4().hex
                graph.invoke({"event_id": event, "request_id": run}, {"configurable": {"thread_id": run}})
                session["run"] = run
            else:
                run = session.get("run")
                if not run or request.form.get("run") != run or choice not in {"approve", "reject"}:
                    abort(400)
                config = {"configurable": {"thread_id": run}}
                if graph.get_state(config).next != ("review",):
                    abort(409)
                graph.invoke(Command(resume=choice), config)
        return redirect(url_for("index"), code=303)
    return app


if __name__ == "__main__":
    create_app(os.getenv("MEDOPS_DB", "requests.sqlite")).run(host=os.getenv("MEDOPS_HOST", "127.0.0.1"), port=5050)
