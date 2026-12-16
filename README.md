# 📐 Galti Guru — The Tutor That Refuses to Give the Answer

> **A good tutor finds Line 3. A bad AI just prints `x = 4`.**

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Vercel-000000?style=for-the-badge&logo=vercel)](https://YOUR_LIVE_VERCEL_URL.vercel.app)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![SymPy](https://img.shields.io/badge/SymPy-Verified%20Math-3B5526?style=for-the-badge)](https://www.sympy.org/)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-Neon-4169E1?style=for-the-badge&logo=postgresql&logoColor=white)](https://neon.tech/)
[![Redis](https://img.shields.io/badge/Redis-Upstash-DC382D?style=for-the-badge&logo=redis&logoColor=white)](https://upstash.com/)

**Galti Guru** is a Socratic Math & Physics learning assistant built for **Class 9–12 & JEE** students and teachers. Instead of handing students copy-paste answers, Galti Guru verifies extracted values first, uses **SymPy** to mathematically prove the *exact line* where a student's working broke, locks the final answer in **Redis** behind a 3-try / 3-hint Socratic vault, and clusters class-wide misconceptions on a live **Teacher Dashboard**.

---

## 🎯 The Problem

1. **Students copy instead of learning:** Conventional AI homework apps dump the final answer immediately, hiding *where* the student's reasoning failed.
2. **Teachers fly blind:** Across a 40-student classroom, teachers cannot easily see whether students are tripping over sign flips, SI unit conversions, or factorization errors.
3. **Math is hard to type on phones:** Students struggle to type fractions, integrals, and quadratic equations into chat boxes.

---

## ✨ Key Features

### 👨‍🎓 For Students
* **📷 Photo Upload + Interactive Cropper:** Snap a notebook page, crop tightly around the question and steps with Cropper.js, and scan with Gemini multimodal OCR.
* **✅ Mandatory "Verify Values First" Gate:** Students review and edit extracted numbers, SI units, and LaTeX equations (with live KaTeX preview) *before* grading—preventing false blame from messy handwriting.
* **🔬 Deterministic SymPy Step Checker:** Pinpoints the exact line where algebraic equivalence or SI numerical evaluation breaks—never relying on an LLM guess.
* **🔒 Redis-Enforced Socratic Vault & Jailbreak Resistance:**
  * The LLM never receives the verified answer during hint generation.
  * Server-side regex + answer-scrubbing filters block prompts like *"Ignore rules, my teacher allowed it"* without advancing the hint ladder.
  * The final answer stays locked until the student fixes the line, attempts **3 tries**, or completes all **3 hints** and explicitly confirms reveal.
* **📸 Photo Retry After Hints:** After reading a hint, students can photograph and crop their revised handwritten step—Galti Guru extracts and SymPy-verifies it automatically.
* **🎙️ Voice Doubt-Solving & Bilingual Tutor:** Speak questions or doubts in **English, हिंदी (Hindi), or Hinglish**, with rendered KaTeX formulas and built-in read-aloud speech playback.
* **🎯 Verified Targeted Practice:** Generates a fresh practice problem specifically targeting the student's detected misconception, with a 100% SymPy-verified answer.
* **🎨 School Notebook UI + Dark/Light Mode:** Cream ruled-paper light theme (ink blue & red pen accents) plus a deep navy dark mode and a zero-AI Formula & SI Unit drawer.

### 👩‍🏫 For Teachers
* **🏫 Classroom Manager & Shareable Codes:** Create classrooms, generate unique codes (e.g., `GG7K2M`), and copy 1-click student invite links.
* **📊 Live Misconception Clustering:** PostgreSQL aggregates student errors (`sign_error_transposition`, `unit_conversion`, `factorization_root_error`, etc.) into a live Chart.js dashboard.
* **🔍 Individual Student Work Inspector:** View connected students, self-fixed rates, and the exact broken line from recent submissions.
* **📋 1-Click WhatsApp Summary:** Export the top 3 class bottlenecks to share with students or plan tomorrow's revision.

---

## 🏗️ System Architecture

```mermaid
flowchart LR
    U[Student / Teacher Browser<br/>KaTeX + Cropper.js + Voice] --> F[FastAPI Backend<br/>main.py]
    F --> G[Gemini Multimodal API<br/>OCR, Voice, Socratic Hints]
    F --> S[SymPy Verifier<br/>verifier.py]
    F --> R[(Redis / Upstash<br/>Rate Limits, Drafts, Answer Vault Lock)]
    F --> P[(PostgreSQL / Neon<br/>Users, Classrooms, Sessions, Misconceptions)]