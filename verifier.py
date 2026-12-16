import multiprocessing
import re
import sympy as sp
from sympy.parsing.latex import parse_latex
from sympy.parsing.sympy_parser import (
    parse_expr,
    standard_transformations,
    implicit_multiplication_application,
    convert_xor,
)

TRANSFORMS = standard_transformations + (implicit_multiplication_application, convert_xor)

UNIT_TO_SI = {
    "km/h": 1 / 3.6, "kmph": 1 / 3.6, "cm": 0.01, "mm": 0.001,
    "km": 1000.0, "g": 0.001, "gm": 0.001, "min": 60.0, "hr": 3600.0, "h": 3600.0,
}


def _safe_parse_single(s: str):
    s = s.strip().replace("$", "").replace("\\left", "").replace("\\right", "").strip()
    if not s or len(s) > 200:
        raise ValueError("Expression empty or too long.")
    try:
        return parse_latex(s, backend="lark")
    except Exception:
        if "=" in s:
            lhs_s, rhs_s = s.split("=", 1)
            return sp.Eq(
                parse_expr(lhs_s, transformations=TRANSFORMS),
                parse_expr(rhs_s, transformations=TRANSFORMS),
            )
        return parse_expr(s, transformations=TRANSFORMS)


def _normalize_given(given_values: list[dict]) -> dict:
    subs_map = {}
    for item in given_values or []:
        sym_name = str(item.get("symbol", "")).strip()
        val_raw = item.get("value")
        unit = str(item.get("unit", "")).strip().lower()
        if not sym_name or val_raw is None:
            continue
        try:
            num = float(re.findall(r"-?\d+\.?\d*", str(val_raw))[0])
            subs_map[sp.Symbol(sym_name)] = num * UNIT_TO_SI.get(unit, 1.0)
        except Exception:
            continue
    return subs_map


def _solve_step_str(step_str: str, target_sym, subs_map):
    cleaned = step_str.strip()
    if re.search(r"\bor\b|,", cleaned, flags=re.IGNORECASE) and "=" in cleaned:
        parts = [p.strip() for p in re.split(r"\bor\b|,", cleaned, flags=re.IGNORECASE) if p.strip()]
        combined = sp.EmptySet
        for p in parts:
            piece = p if "=" in p else f"{target_sym} = {p}"
            expr = _safe_parse_single(piece)
            if isinstance(expr, sp.Equality):
                eq_expr = sp.simplify(expr.lhs - expr.rhs)
                if subs_map:
                    eq_expr = eq_expr.subs({k: v for k, v in subs_map.items() if k != target_sym})
                combined = sp.Union(combined, sp.solveset(eq_expr, target_sym, domain=sp.S.Complexes))
        return ("set", combined)

    expr = _safe_parse_single(cleaned)
    if isinstance(expr, sp.Equality):
        eq_expr = sp.simplify(expr.lhs - expr.rhs)
        if subs_map:
            eq_expr = eq_expr.subs({k: v for k, v in subs_map.items() if k != target_sym})
        if target_sym in eq_expr.free_symbols:
            return ("set", sp.solveset(eq_expr, target_sym, domain=sp.S.Complexes))
        return ("bool", abs(complex(eq_expr.evalf())) < 1e-3)

    val = expr.subs(subs_map) if subs_map else expr
    return ("expr", sp.simplify(val))


def _verify_worker(queue, steps, target_var, given_values):
    try:
        target_sym = sp.Symbol(target_var.strip() or "x")
        subs_map = _normalize_given(given_values)
        if not steps:
            queue.put({"first_error_step": 1, "verified_final_answer": "N/A", "reason": "No steps provided.", "all_correct": False})
            return

        base_kind, base_val = _solve_step_str(steps[0], target_sym, subs_map)
        verified_answer = str(base_val)
        if base_kind == "set" and isinstance(base_val, sp.FiniteSet):
            verified_answer = f"{target_var} = " + ", ".join(str(v) for v in base_val)

        if len(steps) < 2:
            queue.put({
                "first_error_step": 1,
                "verified_final_answer": verified_answer,
                "reason": "Only the starting equation was found. Add your working steps so Galti Guru can check where you slipped.",
                "all_correct": False,
            })
            return

        for idx, step_text in enumerate(steps[1:], start=2):
            try:
                kind, val = _solve_step_str(step_text, target_sym, subs_map)
            except Exception:
                queue.put({
                    "first_error_step": idx,
                    "verified_final_answer": verified_answer,
                    "reason": f"Line {idx} ({step_text}) could not be verified as a valid step.",
                    "all_correct": False,
                })
                return

            if kind == "bool" and val is False:
                queue.put({
                    "first_error_step": idx,
                    "verified_final_answer": verified_answer,
                    "reason": f"Line {idx} ({step_text}) is numerically false after substituting the given SI values.",
                    "all_correct": False,
                })
                return
            elif kind == "set" and base_kind == "set":
                if val != base_val:
                    queue.put({
                        "first_error_step": idx,
                        "verified_final_answer": verified_answer,
                        "reason": f"Line {idx} ({step_text}) changed the solution set from {base_val} to {val}.",
                        "all_correct": False,
                    })
                    return
            elif kind == "expr" and base_kind == "expr":
                if sp.simplify(val - base_val) != 0:
                    queue.put({
                        "first_error_step": idx,
                        "verified_final_answer": verified_answer,
                        "reason": f"Line {idx} ({step_text}) is not algebraically equivalent to Line 1.",
                        "all_correct": False,
                    })
                    return
            elif kind != base_kind:
                queue.put({
                    "first_error_step": idx,
                    "verified_final_answer": verified_answer,
                    "reason": f"Line {idx} ({step_text}) changed equation form or is missing '='.",
                    "all_correct": False,
                })
                return

        queue.put({
            "first_error_step": None,
            "verified_final_answer": verified_answer,
            "reason": "Every step is mathematically consistent!",
            "all_correct": True,
        })
    except Exception as e:
        queue.put({
            "first_error_step": 1,
            "verified_final_answer": "Could not symbolically solve",
            "reason": f"SymPy check error: {str(e)}",
            "all_correct": False,
        })


from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeout
import os


def _run_direct(steps, target_var, given_values):
    """In-process verification used on serverless platforms (Vercel)."""
    for st in steps:
        if len(st) > 200 or re.search(r"(\^|\*\*)\s*\{?\d{3,}", st):
            return {
                "first_error_step": 1,
                "verified_final_answer": "Unsafe",
                "reason": "Expression is too large to verify safely.",
                "all_correct": False,
            }

    class _LocalBox:
        def __init__(self):
            self.value = None
        def put(self, v):
            self.value = v

    box = _LocalBox()
    _verify_worker(box, steps, target_var, given_values)
    return box.value or {
        "first_error_step": 1,
        "verified_final_answer": "Error",
        "reason": "Verification failed.",
        "all_correct": False,
    }


def verify_steps(steps: list[str], target_var: str = "x", given_values: list[dict] | None = None) -> dict:
    given = given_values or []
    # Vercel serverless functions lack /dev/shm for multiprocessing.Queue
    if os.getenv("VERCEL"):
        with ThreadPoolExecutor(max_workers=1) as pool:
            fut = pool.submit(_run_direct, steps, target_var, given)
            try:
                return fut.result(timeout=2.5)
            except FuturesTimeout:
                return {
                    "first_error_step": 1,
                    "verified_final_answer": "Timeout",
                    "reason": "Expression took too long to verify safely.",
                    "all_correct": False,
                }

    q = multiprocessing.Queue()
    p = multiprocessing.Process(target=_verify_worker, args=(q, steps, target_var, given))
    p.start()
    p.join(timeout=2.5)
    if p.is_alive():
        p.terminate()
        p.join()
        return {"first_error_step": 1, "verified_final_answer": "Timeout", "reason": "Timed out safely.", "all_correct": False}
    return q.get() if not q.empty() else {"first_error_step": 1, "verified_final_answer": "Error", "reason": "Check failed.", "all_correct": False}

def check_student_fix(base_step: str, fixed_step: str, target_var: str = "x", given_values: list[dict] | None = None) -> bool:
    return bool(verify_steps([base_step, fixed_step], target_var=target_var, given_values=given_values).get("all_correct"))


def solve_single_equation(equation_str: str, target_var: str = "x") -> str | None:
    ans = verify_steps([equation_str, equation_str], target_var=target_var).get("verified_final_answer")
    return None if ans in (None, "Timeout", "Error", "N/A", "Could not symbolically solve") else ans