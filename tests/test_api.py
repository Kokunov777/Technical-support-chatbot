"""Интеграционные тесты HTTP API (FastAPI TestClient)."""

from .helpers import (
    USER_PASSWORD,
    login,
    login_admin,
    make_docx,
    make_pdf,
    make_txt,
    register,
)


def test_health_and_config(client):
    health = client.get("/api/health")
    assert health.status_code == 200
    data = health.json()
    assert data["status"] == "ok"
    assert data["documents"] >= 3
    assert data["chunks"] > 0
    assert data["index"]["backend_name"] == "local"

    config = client.get("/api/config").json()
    assert {".pdf", ".docx", ".txt"}.issubset(set(config["supported_extensions"]))
    assert config["llm"]["provider"] == "extractive"
    assert config["min_grounding"] == 0.25


def test_auth_flow(client):
    user = register(client, prefix="auth")
    me = client.get("/api/auth/me").json()["user"]
    assert me["id"] == user["id"]

    assert client.post("/api/auth/logout").status_code == 200
    assert client.get("/api/chats").status_code == 401

    assert (
        client.post(
            "/api/auth/login",
            json={"username": user["username"], "password": "wrong-password"},
        ).status_code
        == 401
    )

    logged = login(client, user["username"], USER_PASSWORD)
    assert logged["username"] == user["username"]


def test_chat_rag_history_and_feedback(client):
    register(client, prefix="chat")
    chat = client.post("/api/chats", json={"title": "Тест"}).json()["chat"]

    response = client.post(
        f"/api/chats/{chat['id']}/messages",
        json={"content": "Что делать при ошибке ERR-101?"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["assistant_message"]["citations"]
    assert body["meta"]["grounding"] >= 0.25
    assert body["meta"]["use_rag"] is True

    messages = client.get(f"/api/chats/{chat['id']}/messages").json()["messages"]
    assert [item["role"] for item in messages] == ["user", "assistant"]

    rejected = client.post(
        f"/api/chats/{chat['id']}/messages",
        json={"content": "Кто президент Франции?"},
    )
    assert rejected.status_code == 200
    rejected_body = rejected.json()
    assert rejected_body["assistant_message"]["citations"] == []
    assert "не относится" in rejected_body["assistant_message"]["content"]

    log_id = body["meta"]["log_id"]
    assert client.post(f"/api/feedback/{log_id}", json={"value": 1}).status_code == 200

    stats = client.get("/api/stats").json()["stats"]
    assert stats["queries"] >= 2
    assert stats["messages"] >= 2


def test_compare_rag_and_no_rag(client):
    register(client, prefix="cmp")
    data = client.post(
        "/api/compare",
        json={"question": "Как сбросить пароль пользователя?"},
    ).json()
    assert data["rag"]["citations"]
    assert "RAG" in data["no_rag"]["answer"]
    assert data["rag"]["grounding"] >= 0.25


def test_non_admin_cannot_manage_documents(client, tmp_path):
    register(client, prefix="simple")
    txt = make_txt(tmp_path / "export.txt")
    with txt.open("rb") as handle:
        response = client.post(
            "/api/documents",
            files={"file": ("export.txt", handle, "text/plain")},
        )
    assert response.status_code == 403
    assert client.get("/api/admin/logs").status_code == 403
    assert client.post("/api/documents/reindex").status_code == 403


def test_admin_upload_delete_reindex(client, tmp_path):
    login_admin(client)

    uploads = [
        (make_txt(tmp_path / "export.txt"), "text/plain"),
        (
            make_docx(tmp_path / "backup.docx"),
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        ),
        (
            make_pdf(
                tmp_path / "manual.pdf",
                "Backup configuration guide. Create a schedule and keep copies.",
            ),
            "application/pdf",
        ),
    ]
    uploaded_ids: list[str] = []
    for path, mime in uploads:
        with path.open("rb") as handle:
            response = client.post(
                "/api/documents",
                files={"file": (path.name, handle, mime)},
            )
        assert response.status_code == 200, response.text
        document = response.json()["document"]
        assert document["status"] == "ready"
        assert document["chunks"] >= 1
        uploaded_ids.append(document["id"])

    listed = client.get("/api/documents").json()["documents"]
    listed_ids = {document["id"] for document in listed}
    assert set(uploaded_ids).issubset(listed_ids)

    health = client.get("/api/health").json()
    assert health["documents"] >= 3 + len(uploaded_ids)

    for document_id in uploaded_ids:
        assert client.delete(f"/api/documents/{document_id}").status_code == 200
    remaining = {document["id"] for document in client.get("/api/documents").json()["documents"]}
    assert not (set(uploaded_ids) & remaining)

    reindex = client.post("/api/documents/reindex")
    assert reindex.status_code == 200
    assert reindex.json()["failed"] == 0


def test_chats_are_isolated_between_users(client):
    alice = register(client, prefix="alice")
    chat = client.post("/api/chats", json={"title": "Диалог Алисы"}).json()["chat"]
    reply = client.post(
        f"/api/chats/{chat['id']}/messages",
        json={"content": "Что делать при ошибке ERR-101?"},
    ).json()
    log_id = reply["meta"]["log_id"]
    assert reply["assistant_message"]["citations"]

    bob = register(client, prefix="bob")
    assert bob["id"] != alice["id"]

    listed = client.get("/api/chats").json()["chats"]
    assert all(item["id"] != chat["id"] for item in listed)
    assert client.get(f"/api/chats/{chat['id']}/messages").status_code == 404
    assert (
        client.post(
            f"/api/chats/{chat['id']}/messages",
            json={"content": "Чужой вопрос"},
        ).status_code
        == 404
    )
    assert (
        client.patch(
            f"/api/chats/{chat['id']}",
            json={"title": "Перехват"},
        ).status_code
        == 404
    )
    assert client.delete(f"/api/chats/{chat['id']}").status_code == 404
    # Чужую запись журнала нельзя оценить.
    assert client.post(f"/api/feedback/{log_id}", json={"value": -1}).status_code == 404

    login(client, alice["username"], USER_PASSWORD)
    messages = client.get(f"/api/chats/{chat['id']}/messages").json()["messages"]
    assert [item["role"] for item in messages] == ["user", "assistant"]
    assert client.post(f"/api/feedback/{log_id}", json={"value": 1}).status_code == 200


def test_query_logs_store_question_answer_and_retrieval(client):
    register(client, prefix="logger")
    chat = client.post("/api/chats", json={"title": "Журнал"}).json()["chat"]
    question = "Что делать при ошибке ERR-101?"
    body = client.post(
        f"/api/chats/{chat['id']}/messages",
        json={"content": question},
    ).json()
    log_id = body["meta"]["log_id"]

    login_admin(client)
    logs = client.get("/api/admin/logs", params={"limit": 100}).json()["logs"]
    entry = next(item for item in logs if item["id"] == log_id)
    assert entry["question"] == question
    assert entry["answer"] == body["assistant_message"]["content"]
    assert entry["use_rag"] == 1
    assert entry["provider"] == "extractive"
    assert entry["retrieved"], "в журнал должны попадать найденные чанки"
    assert all(item["score"] > 0 for item in entry["retrieved"])


def test_unsupported_upload_is_rejected(client, tmp_path):
    login_admin(client)
    path = tmp_path / "data.csv"
    path.write_text("a,b\n1,2", encoding="utf-8")
    with path.open("rb") as handle:
        response = client.post(
            "/api/documents",
            files={"file": ("data.csv", handle, "text/csv")},
        )
    assert response.status_code == 400
    assert "не поддерживается" in response.text.lower()
