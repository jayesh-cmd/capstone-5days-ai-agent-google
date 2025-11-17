import os
import json
import re
import asyncio
from typing import Dict, Optional, List
from dotenv import load_dotenv
from openai import AsyncOpenAI
from playwright.async_api import async_playwright, Browser, BrowserContext, Page

load_dotenv()

OPENAI_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_KEY:
    raise RuntimeError("Set OPENAI_API_KEY in environment or .env")

client = AsyncOpenAI(api_key=OPENAI_KEY)

# GLOBALS
_pw = None
_browser: Optional[Browser] = None
_context: Optional[BrowserContext] = None
_page: Optional[Page] = None

# conversation short-term memory (last 20 msgs)
MEMORY: List[Dict] = []

STATE = {
    "mode": None,                    
    "followup_needed": False,        
    "outfit_memory": {},             
    "last_shopping_request": None
}

HNM_BASE = "https://www2.hm.com/en_us/search-results.html?q="

USER_PROFILE = {
    "gender": "male",
    "size": "M",
    "fit": "oversized",
    "colors": "dark & light aesthetic"
}

# MEMORY helpers
def remember(role: str, content: str):
    """Keep last 20 messages in MEMORY."""
    if content is None:
        content = ""
    MEMORY.append({"role": role, "content": content})
    if len(MEMORY) > 20:
        del MEMORY[:-20]

# BROWSER INIT
async def init_browser():
    global _pw, _browser, _context, _page
    if _page:
        return _page

    _pw = await async_playwright().start()
    _browser = await _pw.chromium.launch(headless=False, args=["--start-maximized"])
    _context = await _browser.new_context(viewport={"width": 1500, "height": 900})
    _page = await _context.new_page()

    print("🌐 Browser ready (H&M US).")
    return _page

# INTENT DETECTOR
async def detect_intent(msg: str) -> str:
    system = """
Classify the user's message into ONE word ONLY:

"chat" → greetings, casual talk
"shirt" → asking for shirt / top / styling top
"bottom" → asking for pants / bottom
"help" → general help (not shopping)

Return ONLY one of: chat, shirt, bottom, help
"""
    try:
        resp = await client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": msg}
            ],
            temperature=0.0,
            max_tokens=16,
        )
        return resp.choices[0].message.content.strip().lower()
    except Exception as e:
        text = msg.lower()
        if any(w in text for w in ("shirt", "tee", "t-shirt", "top")):
            return "shirt"
        if any(w in text for w in ("pant", "jean", "trouser", "bottom")):
            return "bottom"
        if any(w in text for w in ("help", "assist", "support")):
            return "help"
        return "chat"

# FOLLOW-UP QUESTION (LLM-driven, ONLY ONCE)
async def generate_followup(user_msg: str) -> str:
    system = """
You are Jay's friendly fashion buddy. Ask ONE short, natural question that helps
decide what to search for at H&M for a shirt. Use casual tone and call the user "Jey".
Ask only one question (e.g. "Night or day?", "Chill or classy?").
Return the single question only.
"""
    try:
        resp = await client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user_msg}
            ],
            temperature=0.7,
            max_tokens=40,
        )
        return resp.choices[0].message.content.strip()
    except Exception as e:
        return "Is this a day or night plan, Jey?"

# BUILD FINAL SHIRT CHOICE JSON (LLM)
async def build_shirt_choice(info: Dict):
    system = """
You are a concise fashion assistant for Jey (male, size M, oversized fit, likes dark & light colors).
Given the user's original request and a short follow-up answer, produce a JSON object with keys:
- reason: a short natural sentence explaining the choice
- query: a clean 2-4 word H&M search query for men
- color: chosen color (single word)

Return JSON only, no extra text.
"""
    try:
        resp = await client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": json.dumps(info, ensure_ascii=False)}
            ],
            temperature=0.6,
            max_tokens=200,
        )
        text = resp.choices[0].message.content.strip()
        return json.loads(text)
    except Exception as e:
        return {
            "reason": "I picked a dark oversized shirt since it's a night coffee date and you like oversized fits.",
            "query": "men oversized black shirt",
            "color": "black"
        }

# BUILD BOTTOM CHOICE (LLM)
async def build_bottom_choice(shirt_color: str):
    system = """
You're Jey's fashion buddy. Given the shirt color, return JSON:
{ "reason": "...", "query": "men slim beige pants" }
Return JSON only.
"""
    try:
        resp = await client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": shirt_color}
            ],
            temperature=0.6,
            max_tokens=120,
        )
        return json.loads(resp.choices[0].message.content.strip())
    except Exception:
        return {"reason": "Beige chinos pair well with that color.", "query": "men beige pants"}

# SEARCH TOOL (open H&M search page)
async def search_hnm(query: str):
    try:
        page = await init_browser()
        q = query.replace(" ", "%20")
        await page.goto(HNM_BASE + q, wait_until="domcontentloaded")
        return f"Searching **{query}** on H&M… check your browser."
    except Exception as e:
        return f"Failed to open browser/search: {e}"

# MAIN BRAIN LOGIC
async def brain(user_msg: str) -> str:
    remember("user", user_msg)

    if STATE.get("followup_needed"):
        STATE["followup_needed"] = False
        STATE["mode"] = "shirt"

        orig = STATE.get("last_shopping_request") or ""
        info = {
            "original_request": orig,
            "followup": user_msg,
            **USER_PROFILE
        }

        choice = await build_shirt_choice(info)
        color = choice.get("color")
        if color:
            STATE["outfit_memory"]["shirt_color"] = color

        assistant_text = f"{choice.get('reason','')} \n\n{await search_hnm(choice.get('query',''))}"
        remember("assistant", assistant_text)
        return assistant_text

    intent = await detect_intent(user_msg)

    if intent == "shirt":
        STATE["last_shopping_request"] = user_msg
        follow_q = await generate_followup(user_msg)
        STATE["followup_needed"] = True
        STATE["mode"] = "shirt"
        remember("assistant", follow_q)
        return follow_q

    if intent == "bottom":
        if "shirt_color" not in STATE["outfit_memory"]:
            prompt = "Tell me which shirt you picked first, Jey (or say the color)."
            remember("assistant", prompt)
            return prompt

        bottom = await build_bottom_choice(STATE["outfit_memory"]["shirt_color"])
        STATE["mode"] = "bottom"
        assistant_text = f"{bottom.get('reason','')}\n\n{await search_hnm(bottom.get('query',''))}"
        remember("assistant", assistant_text)
        return assistant_text

    if intent == "chat":
        response = "I'm here Jey — tell me what's up."
        remember("assistant", response)
        return response

    if intent == "help":
        response = "Tell me Jey, what do you need?"
        remember("assistant", response)
        return response

    response = "Tell me more, Jey."
    remember("assistant", response)
    return response