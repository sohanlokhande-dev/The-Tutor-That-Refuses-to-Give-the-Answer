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

# Simple SI conversion multipliers for Class 9-12 Physics numericals
UNIT_TO_SI = {
    "km/h": 1 / 3.6,
    "kmph": 1 / 3.6,
    "cm": 0.01,
    "mm": 0.001,
    "km": 1000.0,
    "g": 0.001,
    "gm": 0.001,
    "min": 60.0,
    "hr": 3600.0,
    "h": 3600.0,
}


def _safe_parse(step_str: str):
    """Safely parse LaTeX or plain algebra string into a SymPy Eq or Expr."""
    s = step_str.strip()
    if not s or len(s) > 200:
        raise ValueError("Expression empty or too long.")
    # Remove common LaTeX wrappers
    s = s.replace("$", "").replace("\\left", "").replace("\\right", "").strip()

    try:
        return parse_latex(s, backend="lark")
    except Exception:
        # Fallback for plain typed equations like "x^2 - 5x + 6 = 0"
        if "=" in s:
            lhs_s, rhs_s = s.split("=", 1)
            return sp.Eq(
                parse_expr(lhs_s, transformations=TRANSFORMS),
                parse_expr(rhs_s, transformations=TRANSFORMS),
            )
        return parse_expr(s, transformations=TRANSFORMS)


def _normalize_given_values(given_values: list[dict]) -> dict:
    """Converts extracted given values into SI numeric dict {Symbol: float}."""
    subs_map = {}
    for item in given_values or []:
        sym_name = str(item.get("symbol", "")).strip()
        val_raw = item.get("value")
        unit = str(item.get("unit", "")).strip().lower()
        if not sym_name or val_raw is None:
            continue
        try:
            num = float(re.findall(r"-?\d+\.?\d*", str(val_raw))[0])
            mult = UNIT_TO_SI.get(unit, 1.0)
            subs_map[sp.Symbol(sym_name)] = num * mult
        except Exception:
            continue
    return subs_map


def _solve_step(expr, target_sym, subs_map):
    """Returns canonical solution set or numeric evaluation for a step."""
    if isinstance(expr, sp.Equality):
        eq_expr = sp.simplify(expr.lhs - expr.rhs)
        if subs_map:
            eq_expr = eq_expr.subs({k: v for k, v in subs_map.items() if k != target_sym})
        if target_sym in eq_expr.free_symbols:
            sol = sp.solveset(eq_expr, target_sym, domain=sp.S.Complexes)
            return ("set", sol)
        return ("bool", abs(complex(eq_expr.evalf())) < 1e-3)
    else:
        val = expr.subs(subs_map) if subs_map else expr
        return ("expr", sp.simplify(val))


def _verify_worker(queue, steps, target_var, given_values):
    try:
        target_sym = sp.Symbol(target_var.strip() or "x")
        subs_map = _normalize_given_values(given_values)
        parsed_results = []

        for idx, step in enumerate(steps):
            expr = _safe_parse(step)
            res = _solve_step(expr, target_sym, subs_map)
            parsed_results.append((idx + 1, step, expr, res))

        if not parsed_results:
            queue.put({
                "first_error_step": None,
                "verified_final_answer": "N/A",
                "reason": "No mathematical steps provided.",
                "all_correct": False,
            })
            return

        # Step 1 defines the ground-truth mathematical equation/problem
        base_kind, base_val = parsed_results[0][3]
        verified_answer = str(base_val)

        # Format clean answer string
        if base_kind == "set" and isinstance(base_val, sp.FiniteSet):
            pretty_vals = ", ".join(str(v) for v in base_val)
            verified_answer = f"{target_var} = {pretty_vals}"

        for step_num, step_text, expr, (kind, val) in parsed_results[1:]:
            if kind == "bool" and val is False:
                queue.put({
                    "first_error_step": step_num,
                    "verified_final_answer": verified_answer,
                    "reason": f"Line {step_num} ({step_text}) is numerically false after substituting the given SI values.",
                    "all_correct": False,
                })
                return
            if kind == "set" and base_kind == "set":
                if val != base_val:
                    queue.put({
                        "first_error_step": step_num,
                        "verified_final_answer": verified_answer,
                        "reason": f"Line {step_num} ({step_text}) changed the solution set from {base_val} to {val}.",
                        "all_correct": False,
                    })
                    return
            if kind == "expr" and base_kind == "expr":
                if sp.simplify(val - base_val) != 0:
                    queue.put({
                        "first_error_step": step_num,
                        "verified_final_answer": verified_answer,
                        "reason": f"Line {step_num} ({step_text}) is not algebraically equivalent to the previous step.",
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
            "reason": f"SymPy parse/check error: {str(e)}",
            "all_correct": False,
        })


def verify_steps(steps: list[str], target_var: str = "x", given_values: list[dict] | None = None) -> dict:
    """Runs SymPy verification in a time-boxed subprocess (2.5s limit)."""
    q = multiprocessing.Queue()
    p = multiprocessing.Process(target=_verify_worker, args=(q, steps, target_var, given_values or []))
    p.start()
    p.join(timeout=2.5)
    if p.is_alive():
        p.terminate()
        p.join()
        return {
            "first_error_step": None,
            "verified_final_answer": "Timeout",
            "reason": "Expression took too long to verify safely.",
            "all_correct": False,
        }
    return q.get() if not q.empty() else {
        "first_error_step": None,
        "verified_final_answer": "Error",
        "reason": "Verification failed.",
        "all_correct": False,
    }


def check_student_fix(base_step: str, fixed_step: str, target_var: str = "x", given_values: list[dict] | None = None) -> bool:
    """Checks if the student's newly submitted step matches the original equation's solution."""
    res = verify_steps([base_step, fixed_step], target_var=target_var, given_values=given_values)
    return bool(res.get("all_correct"))


def solve_single_equation(equation_str: str, target_var: str = "x") -> str | None:
    """Computes a 100% SymPy-verified answer for generated practice questions."""
    res = verify_steps([equation_str], target_var=target_var)
    ans = res.get("verified_final_answer")
    if ans in (None, "Timeout", "Error", "N/A", "Could not symbolically solve"):
        return None
    return ans