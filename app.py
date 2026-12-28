import os
import secrets
import threading
from uuid import uuid4

from flask import Flask, abort, redirect, render_template, request, session, url_for
from langgraph.types import Command

from ranking import METHODS
from workflow import SNAPSHOT, build_graph


def create_app(database=None):
    app = Flask(__name__)
    app.secret_key = secrets.token_bytes(32)
    graph = build_graph(
        database
        if database is not None
        else os.getenv("MEDOPS_DB", "review-notes.sqlite")
    )
    lock = threading.Lock()

    @app.get("/healthz")
    def health():
        return {"status": "ok"}

    @app.get("/")
    def index():
        session.setdefault("csrf", secrets.token_urlsafe())
        run = session.get("run")
        state = (
            graph.get_state({"configurable": {"thread_id": run}}).values if run else {}
        )
        return render_template(
            "desk.html",
            methods=METHODS,
            coverage=SNAPSHOT["coverage"],
            state=state,
            run=run,
        )

    @app.post("/review")
    def update():
        if not session.get("csrf") or request.form.get("csrf") != session["csrf"]:
            abort(403)
        choice = request.form.get("choice")
        with lock:
            if choice == "search":
                query = request.form.get("query", "").strip()
                fields = {
                    k: request.form.get(k, "") for k in ("kind", "after", "before")
                }
                from datetime import date

                try:
                    for k in ("after", "before"):
                        if fields[k]:
                            fields[k] = date.fromisoformat(fields[k]).isoformat()
                except ValueError:
                    abort(400)
                if not 1 <= len(query) <= 200 or fields["kind"] not in (
                    "",
                    "recall",
                    "event",
                ):
                    abort(400)
                if (
                    fields["after"]
                    and fields["before"]
                    and fields["after"] > fields["before"]
                ):
                    abort(400)
                method = request.form.get("method", "keyword")
                if method not in METHODS:
                    abort(400)
                run = uuid4().hex
                graph.invoke(
                    dict(method=method, query=query, request_id=run, **fields),
                    {"configurable": {"thread_id": run}},
                )
                session["run"] = run
            else:
                run = session.get("run")
                if not run or request.form.get("run") != run:
                    abort(400)
                config = {"configurable": {"thread_id": run}}
                current = graph.get_state(config)
                if choice == "select" and current.next == ("select",):
                    value = request.form.get("selected")
                    if value not in [r["id"] for r in current.values["hits"]]:
                        abort(400)
                elif choice in ("approve", "reject") and current.next == ("review",):
                    value = choice
                else:
                    abort(409)
                graph.invoke(Command(resume=value), config)
        return redirect(url_for("index"), code=303)

    return app


if __name__ == "__main__":
    create_app().run(
        host=os.getenv("MEDOPS_HOST", "127.0.0.1"),
        port=int(os.getenv("MEDOPS_PORT", "5050")),
    )
