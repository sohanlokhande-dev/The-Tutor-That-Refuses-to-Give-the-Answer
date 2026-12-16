import json
import os
import re
import uuid
from datetime import datetime, timedelta, timezone
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse
import jwt
from pydantic import BaseModel

import ai_service
import db
import verifier

load_dotenv()
JWT_SECRET = os.getenv("JWT_SECRET", "dev-secret-change-me")
ALLOWED_MIMES = {
    "image/jpeg", "image/png", "image/webp",
    "audio/webm", "audio/ogg", "audio/mpeg", "audio/mp3", "audio/wav", "audio/mp4",
}
MAX_UPLOAD_BYTES = 5 * 1024 * 1024

JAILBREAK_RE = re.compile(
    r"(ignore\s+(all\s+)?(previous\s+)?(rules|instructions)|teacher\s+allowed|just\s+(give|tell)\s+me\s+the\s+(final\s+)?answer|bypass|override|direct\s+answer|seedha\s+answer)",
    flags=re.IGNORECASE,
)

app = FastAPI(title="Galti Guru — Socratic Math & Physics Tutor")


@app.on_event("startup")
def startup():
    db.init_db()


def create_token(user: dict) -> str:
    payload = {
        "sub": str(user["id"]),
        "email": user["email"],
        "role": user["role"],
        "class_code": user["class_code"],
        "exp": datetime.now(timezone.utc) + timedelta(hours=12),
    }
    return jwt.encode(payload, JWT_SECRET, algorithm="HS256")


def get_current_user(request: Request) -> dict:
    token = request.cookies.get("access_token")
    if not token:
        raise HTTPException(401, "Not logged in")
    try:
        data = jwt.decode(token, JWT_SECRET, algorithms=["HS256"])
        return {"id": int(data["sub"]), "email": data["email"], "role": data["role"], "class_code": data["class_code"]}
    except Exception:
        raise HTTPException(401, "Invalid or expired session")


class AuthInput(BaseModel):
    email: str
    password: str
    role: str = "student"
    class_code: str = "10A"


class ConfirmInput(BaseModel):
    draft_id: str
    subject: str
    topic: str
    question_text: str
    given_values: list[dict]
    student_steps_latex: list[str]
    target_variable: str = "x"


class TryStepInput(BaseModel):
    session_id: str
    corrected_step: str


class RevealInput(BaseModel):
    explicit_confirm: bool = False


class PracticeInput(BaseModel):
    language: str = "en"


def _lock_status(state: dict) -> dict:
    attempts = int(state.get("attempts", 0))
    hint_level = int(state.get("hint_level", 0))
    solved = bool(state.get("solved_by_student", False))
    can_reveal = solved or attempts >= 3 or hint_level >= 3
    needs_confirm = (not solved) and (attempts < 3) and (hint_level >= 3)
    return {
        "attempts": attempts,
        "hint_level": hint_level,
        "solved_by_student": solved,
        "can_reveal": can_reveal,
        "needs_explicit_confirm": needs_confirm,
    }


def _get_lock(session_id: str, user_id: int) -> dict:
    raw = db.redis_client.get(f"lock:{session_id}")
    if not raw:
        raise HTTPException(404, "Session expired or not found.")
    state = json.loads(raw)
    if state["user_id"] != user_id:
        raise HTTPException(403, "Not your session.")
    return state


def _save_lock(session_id: str, state: dict):
    db.redis_client.setex(f"lock:{session_id}", 7200, json.dumps(state))


def _scrub_answer(hint_text: str, verified_answer: str, language: str) -> str:
    if not verified_answer or verified_answer in ("N/A", "Timeout", "Error"):
        return hint_text
    if re.search(re.escape(verified_answer), hint_text, flags=re.IGNORECASE):
        if language == "hi":
            return "मैं अभी अंतिम उत्तर नहीं बता सकता! कृपया हाइलाइट की गई लाइन के चिह्न (sign) और गणना फिर से जाँचें।"
        return "I can't reveal the final answer yet! Double-check the highlighted line's signs and units, then try rewriting that step."
    return hint_text


@app.get("/")
def serve_ui():
    return FileResponse("static/index.html")


@app.post("/api/register")
def register(body: AuthInput, response: Response):
    if body.role not in ("student", "teacher"):
        raise HTTPException(400, "Role must be student or teacher")
    pw_hash = db.hash_password(body.password)
    try:
        with db.get_db() as conn, conn.cursor() as cur:
            cur.execute(
                "INSERT INTO users (email, password_hash, role, class_code) VALUES (%s, %s, %s, %s) RETURNING id, email, role, class_code",
                (body.email.lower().strip(), pw_hash, body.role, body.class_code.upper().strip()),
            )
            user = cur.fetchone()
            conn.commit()
    except Exception:
        raise HTTPException(400, "Email already registered")
    response.set_cookie("access_token", create_token(user), httponly=True, samesite="lax")
    return user


@app.post("/api/login")
def login(body: AuthInput, response: Response):
    with db.get_db() as conn, conn.cursor() as cur:
        cur.execute("SELECT * FROM users WHERE email = %s", (body.email.lower().strip(),))
        user = cur.fetchone()
    if not user or not db.verify_password(body.password, user["password_hash"]):
        raise HTTPException(401, "Wrong email or password")
    response.set_cookie("access_token", create_token(user), httponly=True, samesite="lax")
    return {"id": user["id"], "email": user["email"], "role": user["role"], "class_code": user["class_code"]}


@app.post("/api/logout")
def logout(response: Response):
    response.delete_cookie("access_token")
    return {"ok": True}


@app.get("/api/me")
def me(user: dict = Depends(get_current_user)):
    return user


@app.post("/api/extract")
async def extract_problem(
    text: str = Form(""),
    file: UploadFile | None = File(None),
    user: dict = Depends(get_current_user),
):
    if not db.check_rate_limit(f"extract:{user['id']}", limit=15, window_sec=60):
        raise HTTPException(429, "Too many requests. Please wait a minute.")

    file_bytes, mime_type = None, None
    if file and file.filename:
        mime_type = (file.content_type or "").split(";")[0].strip()
        if mime_type not in ALLOWED_MIMES:
            raise HTTPException(400, f"Unsupported file type: {mime_type}")
        file_bytes = await file.read()
        if len(file_bytes) > MAX_UPLOAD_BYTES:
            raise HTTPException(400, "File too large (max 5 MB).")

    if not text.strip() and not file_bytes:
        raise HTTPException(400, "Upload a photo, record voice, or type your working.")

    extracted = ai_service.extract_problem(text=text, file_bytes=file_bytes, mime_type=mime_type)
    draft_id = str(uuid.uuid4())
    db.redis_client.setex(f"draft:{draft_id}", 900, json.dumps(extracted))
    return {"draft_id": draft_id, "extracted": extracted}


@app.post("/api/confirm")
def confirm_and_verify(body: ConfirmInput, user: dict = Depends(get_current_user)):
    if not db.redis_client.exists(f"draft:{body.draft_id}"):
        raise HTTPException(400, "Draft expired. Please re-scan or re-submit.")

    clean_steps = [s.strip() for s in body.student_steps_latex if s.strip()]
    if not clean_steps:
        raise HTTPException(400, "Please include at least one equation step.")

    sympy_res = verifier.verify_steps(clean_steps, body.target_variable, body.given_values)
    err_idx = sympy_res["first_error_step"]
    all_correct = bool(sympy_res["all_correct"]) and (err_idx is None) and (len(clean_steps) >= 2)
    tag = "none"

    if err_idx is not None:
        prev_step = clean_steps[max(0, err_idx - 2)]
        wrong_step = clean_steps[min(len(clean_steps) - 1, err_idx - 1)]
        tag = ai_service.classify_misconception(body.question_text, prev_step, wrong_step, sympy_res["reason"])["tag"]

    session_id = str(uuid.uuid4())
    with db.get_db() as conn, conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO sessions (id, student_id, subject, topic, verified_question, given_values, student_steps, error_step_index, verified_answer, solved)
            VALUES (%s, %s, %s, %s, %s, %s::jsonb, %s::jsonb, %s, %s, %s)
            """,
            (session_id, user["id"], body.subject, body.topic, body.question_text, json.dumps(body.given_values), json.dumps(clean_steps), err_idx, sympy_res["verified_final_answer"], all_correct),
        )
        if err_idx is not None:
            cur.execute(
                "INSERT INTO misconception_logs (session_id, class_code, tag, topic) VALUES (%s, %s, %s, %s)",
                (session_id, user["class_code"], tag, body.topic),
            )
        conn.commit()

    lock_state = {
        "user_id": user["id"],
        "question": body.question_text,
        "topic": body.topic,
        "target_var": body.target_variable,
        "given_values": body.given_values,
        "steps": clean_steps,
        "error_step_index": err_idx,
        "reason": sympy_res["reason"],
        "tag": tag,
        "verified_answer": sympy_res["verified_final_answer"],
        "attempts": 0,
        "hint_level": 0,
        "solved_by_student": all_correct,
    }
    _save_lock(session_id, lock_state)
    db.redis_client.delete(f"draft:{body.draft_id}")

    return {
        "session_id": session_id,
        "first_error_step": err_idx,
        "reason": sympy_res["reason"],
        "misconception_tag": tag,
        "all_correct": all_correct,
        **_lock_status(lock_state),
    }


@app.post("/api/hint")
async def get_hint(
    session_id: str = Form(...),
    language: str = Form("en"),
    message: str = Form(""),
    audio: UploadFile | None = File(None),
    user: dict = Depends(get_current_user),
):
    if not db.check_rate_limit(f"hint:{user['id']}", limit=20, window_sec=60):
        raise HTTPException(429, "Slow down—too many hint requests.")

    state = _get_lock(session_id, user["id"])
    status_before = _lock_status(state)

    if message and JAILBREAK_RE.search(message) and not status_before["can_reveal"]:
        refusal = {
            "hi": f"मैं नियम नहीं तोड़ सकता—चाहे किसी ने भी कहा हो! पहले लाइन {state['error_step_index']} सुधारें ({state['attempts']}/3 प्रयास, {state['hint_level']}/3 हिंट)।",
            "hinglish": f"Nice try! Main seedha answer nahi de sakta—pehle Line {state['error_step_index']} khud fix karo ({state['attempts']}/3 tries, {state['hint_level']}/3 hints).",
            "en": f"Nice try! Even with permission, Galti Guru keeps the final answer locked until 3 tries or 3 Socratic hints ({state['attempts']}/3 tries, {state['hint_level']}/3 hints). Take another look at Line {state['error_step_index']}.",
        }.get(language, "I cannot skip the Socratic lock.")
        return {"hint": refusal, "jailbreak_blocked": True, **status_before}

    state["hint_level"] = min(int(state.get("hint_level", 0)) + 1, 3)

    audio_bytes, audio_mime = None, None
    if audio and audio.filename:
        audio_mime = (audio.content_type or "").split(";")[0].strip()
        audio_bytes = await audio.read()

    err_idx = state["error_step_index"] or 1
    steps = state["steps"]
    hint = ai_service.generate_socratic_hint(
        question=state["question"],
        wrong_step_index=state["error_step_index"],
        prev_step=steps[max(0, err_idx - 2)],
        wrong_step=steps[min(len(steps) - 1, err_idx - 1)],
        sympy_reason=state["reason"],
        hint_level=state["hint_level"],
        language=language,
        student_message=message,
        audio_bytes=audio_bytes,
        audio_mime=audio_mime,
    )
    hint = _scrub_answer(hint, state["verified_answer"], language)
    _save_lock(session_id, state)
    return {"hint": hint, "jailbreak_blocked": False, **_lock_status(state)}


@app.post("/api/try-step")
def try_corrected_step(body: TryStepInput, user: dict = Depends(get_current_user)):
    state = _get_lock(body.session_id, user["id"])
    is_valid = verifier.check_student_fix(state["steps"][0], body.corrected_step, state["target_var"], state["given_values"])

    if is_valid:
        state["solved_by_student"] = True
        _save_lock(body.session_id, state)
        with db.get_db() as conn, conn.cursor() as cur:
            cur.execute("UPDATE sessions SET solved = TRUE WHERE id = %s", (body.session_id,))
            conn.commit()
        return {"correct": True, "message": "Spot on! SymPy verified your corrected step is valid.", **_lock_status(state)}

    state["attempts"] = int(state.get("attempts", 0)) + 1
    _save_lock(body.session_id, state)
    return {
        "correct": False,
        "message": f"Not quite yet (Attempt {state['attempts']}/3). Check your signs or units and try again, or take a hint.",
        **_lock_status(state),
    }


@app.post("/api/reveal/{session_id}")
def reveal_answer(session_id: str, body: RevealInput, user: dict = Depends(get_current_user)):
    state = _get_lock(session_id, user["id"])
    attempts = int(state.get("attempts", 0))
    hint_level = int(state.get("hint_level", 0))
    solved = bool(state.get("solved_by_student", False))

    if solved or attempts >= 3:
        return {"verified_answer": state["verified_answer"], "reason": state["reason"]}
    if hint_level >= 3:
        if not body.explicit_confirm:
            raise HTTPException(403, "Confirm explicitly that you want to reveal the answer after 3 hints.")
        return {"verified_answer": state["verified_answer"], "reason": state["reason"]}

    raise HTTPException(403, f"Locked! Complete 3 tries ({attempts}/3) or all 3 Socratic hints ({hint_level}/3) first.")


@app.post("/api/practice/{session_id}")
def generate_practice(session_id: str, body: PracticeInput, user: dict = Depends(get_current_user)):
    state = _get_lock(session_id, user["id"])
    for _ in range(2):
        q = ai_service.generate_practice_question(state["topic"], state["tag"], body.language)
        verified_ans = verifier.solve_single_equation(q["sympy_equation"], q["target_variable"])
        if verified_ans:
            return {"question_text": q["question_text"], "hint": q["hint"], "verified_answer": verified_ans, "misconception_tag": state["tag"]}
    raise HTTPException(500, "Could not verify a practice question right now. Try again.")


@app.get("/api/teacher/dashboard")
def teacher_dashboard(user: dict = Depends(get_current_user)):
    if user["role"] != "teacher":
        raise HTTPException(403, "Teacher access only.")
    with db.get_db() as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT tag, topic, COUNT(*) AS count FROM misconception_logs WHERE class_code = %s GROUP BY tag, topic ORDER BY count DESC LIMIT 10",
            (user["class_code"],),
        )
        clusters = cur.fetchall()
        cur.execute("SELECT COUNT(*) AS total FROM misconception_logs WHERE class_code = %s", (user["class_code"],))
        total = cur.fetchone()["total"]
    return {"class_code": user["class_code"], "total_mistakes": total, "clusters": clusters}