import hashlib
import hmac
import os
import secrets
from dotenv import load_dotenv
import psycopg
from psycopg.rows import dict_row
import redis

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL")
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")

redis_client = redis.from_url(REDIS_URL, decode_responses=True)


def get_db():
    return psycopg.connect(DATABASE_URL, row_factory=dict_row)


def hash_password(password: str) -> str:
    salt = secrets.token_hex(16)
    dk = hashlib.scrypt(password.encode(), salt=salt.encode(), n=16384, r=8, p=1)
    return f"{salt}${dk.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    try:
        salt, hex_key = stored_hash.split("$")
        dk = hashlib.scrypt(password.encode(), salt=salt.encode(), n=16384, r=8, p=1)
        return hmac.compare_digest(dk.hex(), hex_key)
    except Exception:
        return False


def check_rate_limit(key: str, limit: int = 15, window_sec: int = 60) -> bool:
    redis_key = f"rl:{key}"
    count = redis_client.incr(redis_key)
    if count == 1:
        redis_client.expire(redis_key, window_sec)
    return count <= limit


def generate_class_code() -> str:
    alphabet = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
    return "GG" + "".join(secrets.choice(alphabet) for _ in range(4))


def init_db():
    with get_db() as conn:
        with conn.cursor() as cur:
            cur.execute("""
                CREATE TABLE IF NOT EXISTS users (
                    id SERIAL PRIMARY KEY,
                    email TEXT UNIQUE NOT NULL,
                    password_hash TEXT NOT NULL,
                    role TEXT CHECK (role IN ('student', 'teacher')) NOT NULL,
                    class_code TEXT NOT NULL
                );
            """)
            cur.execute("""
                CREATE TABLE IF NOT EXISTS classrooms (
                    id SERIAL PRIMARY KEY,
                    teacher_id INT REFERENCES users(id) NOT NULL,
                    name TEXT NOT NULL,
                    grade TEXT DEFAULT 'Class 10',
                    subject TEXT DEFAULT 'Math & Physics',
                    code TEXT UNIQUE NOT NULL,
                    created_at TIMESTAMP DEFAULT NOW()
                );
            """)
            cur.execute("""
                CREATE TABLE IF NOT EXISTS sessions (
                    id TEXT PRIMARY KEY,
                    student_id INT REFERENCES users(id),
                    subject TEXT,
                    topic TEXT,
                    verified_question TEXT,
                    given_values JSONB,
                    student_steps JSONB,
                    error_step_index INT,
                    verified_answer TEXT,
                    solved BOOLEAN DEFAULT FALSE,
                    created_at TIMESTAMP DEFAULT NOW()
                );
            """)
            cur.execute("""
                CREATE TABLE IF NOT EXISTS misconception_logs (
                    id SERIAL PRIMARY KEY,
                    session_id TEXT REFERENCES sessions(id),
                    class_code TEXT NOT NULL,
                    tag TEXT NOT NULL,
                    topic TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT NOW()
                );
            """)

            demo_users = [
                ("student@school.com", hash_password("student123"), "student", "10A"),
                ("teacher@school.com", hash_password("teacher123"), "teacher", "10A"),
            ]
            for email, pw_hash, role, code in demo_users:
                cur.execute(
                    """
                    INSERT INTO users (email, password_hash, role, class_code)
                    VALUES (%s, %s, %s, %s)
                    ON CONFLICT (email) DO NOTHING;
                    """,
                    (email, pw_hash, role, code),
                )

            cur.execute("SELECT id FROM users WHERE email = %s", ("teacher@school.com",))
            teacher = cur.fetchone()
            if teacher:
                cur.execute(
                    """
                    INSERT INTO classrooms (teacher_id, name, grade, subject, code)
                    VALUES (%s, %s, %s, %s, %s)
                    ON CONFLICT (code) DO NOTHING;
                    """,
                    (teacher["id"], "Class 10-A (Demo)", "Class 10", "Math & Physics", "10A"),
                )
        conn.commit()