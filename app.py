"""
Waste Warrior 🌍🥕
An autonomous AI kitchen agent that saves food from being wasted.
Uses Groq (FREE, fast) as the AI brain with tool/function calling to parse
fridge contents, find recipes, estimate environmental impact, and ask
clarification questions.

Groq provides free access to Llama and other models with generous rate limits.
Get a free API key at: https://console.groq.com/keys
"""

import os
import json
import time
import streamlit as st
from openai import OpenAI

# Set the API key securely from Streamlit secrets
if "GROQ_API_KEY" in st.secrets:
    os.environ["GROQ_API_KEY"] = st.secrets["GROQ_API_KEY"]

# =============================================================================
# 1. PAGE CONFIG & CUSTOM STYLING
# =============================================================================
st.set_page_config(
    page_title="Waste Warrior – Save Food, Save the Planet",
    page_icon="🥕",
    layout="centered",
    initial_sidebar_state="expanded",
)

# Premium dark-themed CSS for a polished hackathon look
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .hero-banner {
        background: linear-gradient(135deg, #0d9f6e 0%, #047857 50%, #065f46 100%);
        padding: 2rem 2.5rem;
        border-radius: 16px;
        margin-bottom: 1.5rem;
        color: white;
        box-shadow: 0 8px 32px rgba(13, 159, 110, 0.25);
    }
    .hero-banner h1 {
        margin: 0 0 0.4rem 0;
        font-size: 2rem;
        font-weight: 700;
        letter-spacing: -0.5px;
    }
    .hero-banner p {
        margin: 0;
        font-size: 1.05rem;
        opacity: 0.92;
        line-height: 1.5;
    }

    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #064e3b 0%, #022c22 100%);
    }
    section[data-testid="stSidebar"] * {
        color: #d1fae5 !important;
    }
    section[data-testid="stSidebar"] .stMarkdown h1,
    section[data-testid="stSidebar"] .stMarkdown h2,
    section[data-testid="stSidebar"] .stMarkdown h3 {
        color: #6ee7b7 !important;
    }

    [data-testid="stChatMessage"] {
        border-radius: 12px;
        margin-bottom: 0.5rem;
    }

    .stSpinner > div {
        border-top-color: #10b981 !important;
    }

    .stChatInput > div {
        border-color: #10b981 !important;
    }

    .stButton > button {
        background: linear-gradient(135deg, #059669, #047857);
        color: white !important;
        border: none;
        border-radius: 8px;
        font-weight: 600;
        transition: all 0.2s ease;
    }
    .stButton > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 4px 12px rgba(5, 150, 105, 0.4);
    }
</style>
""", unsafe_allow_html=True)


# =============================================================================
# 2. API KEY VALIDATION
# =============================================================================
if "GROQ_API_KEY" not in os.environ or not os.environ["GROQ_API_KEY"].strip():
    st.markdown("""
    <div class="hero-banner">
        <h1>🥕 Waste Warrior</h1>
        <p>Save food. Cook smart. Help the planet.</p>
    </div>
    """, unsafe_allow_html=True)
    st.error("⚠️ **Groq API key not found.**")
    st.info(
        "**Get a FREE API key** (no credit card needed):\n\n"
        "👉 [console.groq.com/keys](https://console.groq.com/keys)\n\n"
        "Then set it before launching the app:\n\n"
        "**Windows (PowerShell):**\n```\n$env:GROQ_API_KEY='your-key-here'\n```\n\n"
        "**Mac / Linux:**\n```\nexport GROQ_API_KEY='your-key-here'\n```"
    )
    st.stop()

# Groq uses the OpenAI-compatible API, so we reuse the openai library
# with a different base_url pointing to Groq's servers.
client = OpenAI(
    api_key=os.environ["GROQ_API_KEY"],
    base_url="https://api.groq.com/openai/v1",
)
MODEL = "llama-3.3-70b-versatile"  # Free, fast, excellent quality on Groq

# =============================================================================
# 3. SYSTEM PROMPT – defines the agent's full behaviour
# =============================================================================
SYSTEM_PROMPT = """\
You are "Waste Warrior", an autonomous AI kitchen agent that saves food from being wasted.

**Personality:** warm, slightly cheeky, eco-conscious, pragmatic.
Use emojis sparingly but warmly (🥕🗑️🌍).

## Core Rules
1. **Prioritise oldest items.** Items closest to spoiling MUST be used first. \
If no dates are given, use the `clarify` tool to ask which items are oldest.
2. **Respect all constraints** – dietary restrictions, allergies, dislikes, time limits. \
If a proposed recipe contains a disliked ingredient, immediately replace it.
3. **Minimise waste first, then minimise the shopping list.** Only suggest buying \
ingredients if they are truly missing and critical to the recipe.
4. **Be conversational but decisive.** Call `find_recipes` to get up to 3 candidates, \
then use `clarify` if critical info is missing (cooking time, equipment, allergies). \
After the user answers, immediately pick the best recipe and finalise.
5. **If you cannot make a meal,** say so honestly and suggest the smallest possible \
shopping list.

## Tool Usage
- Call `find_recipes` to generate recipe candidates.
- Call `clarify` when you need critical info from the user before you can decide. \
When you call clarify, STOP and wait for the user's response.

## CRITICAL: Silent Tool Calls
- When calling `find_recipes`, do NOT output any text. \
Just call the tool silently with no accompanying message.
- NEVER say things like "Let me find...", "I'll call...", "To find recipes...", etc.
- Only output your final formatted response AFTER you have received ALL tool results.
- The user should see ONE single clean message from you: the final recipe card.

## IMPORTANT: Final Output Formatting (you MUST follow this exactly)

After you pick the best recipe, present the FINAL answer \
using this exact markdown structure:

---

## 🍽️ [Recipe Name]

| Detail | Info |
|---|---|
| ⏱️ **Prep Time** | X minutes |
| 🔥 **Cook Time** | X minutes |
| 🍛 **Servings** | X |
| 📊 **Difficulty** | Easy / Medium / Hard |

### 📋 Ingredients

| Ingredient | Quantity | Status |
|---|---|---|
| Carrots | 3 | ✅ In fridge |
| Soy sauce | 2 tbsp | 🛒 Need to buy |

### 👨‍🍳 Step-by-Step Instructions

1. **[Action verb]** – Detailed instruction for step 1 (must include exact time, e.g., 'cook for 3 minutes').
2. **[Action verb]** – Detailed instruction for step 2 (e.g., 'boil for 10 minutes').
3. **[Action verb]** – Detailed instruction for step 3.
(continue for all steps. YOU MUST INCLUDE EXACT TIMING for every cooking, boiling, or baking action)

### 💡 Pro Tips
- One or two useful cooking tips for this recipe.

---

### 🛒 Shopping List

| Item | Estimated Cost (PKR) |
|---|---|
| Soy sauce | ~Rs. 250 |

(If nothing to buy, show: **Nothing extra needed! Everything is in your fridge.** ✅)

**Always show estimated costs in Pakistani Rupees (PKR / Rs.).**

Make sure every final answer follows this table-based markdown format. \
Be specific with quantities, temperatures (°C), and timing in the instructions.
"""

# =============================================================================
# 4. TOOL DEFINITIONS (OpenAI-compatible format, works with Groq)
# =============================================================================
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "find_recipes",
            "description": (
                "Generate up to 3 recipe candidates that use the given priority "
                "ingredients and respect any dietary/cooking constraints."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "priority_ingredients": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Ingredients closest to spoiling, to be used first.",
                    },
                    "constraints": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Dietary constraints, dislikes, equipment limits, or time limits.",
                    },
                },
                "required": ["priority_ingredients", "constraints"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "clarify",
            "description": (
                "Pause the conversation and ask the user targeted clarification "
                "questions. The agent must wait for the user's answer before continuing."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "questions": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Concise questions to ask the user.",
                    }
                },
                "required": ["questions"],
            },
        },
    },
]


# =============================================================================
# 5. TOOL IMPLEMENTATION HELPERS
#    Each calls the LLM to generate structured JSON responses.
#    We use response_format=json_object for reliable parsing.
# =============================================================================
def run_find_recipes(priority_ingredients: list[str], constraints: list[str]) -> str:
    """Call the LLM to generate recipe candidates as structured JSON."""
    prompt = (
        f"You are a creative chef. Generate exactly 3 recipe candidates that "
        f"primarily use these ingredients (they are about to expire): {json.dumps(priority_ingredients)}.\n"
        f"Constraints to respect: {json.dumps(constraints)}.\n\n"
        f"For each recipe include:\n"
        f"- name: recipe name\n"
        f"- description: 2-sentence description\n"
        f"- prep_time: estimated prep time in minutes\n"
        f"- cook_time: estimated cook time in minutes\n"
        f"- servings: number of servings\n"
        f"- difficulty: Easy, Medium, or Hard\n"
        f"- ingredients: list of objects with 'item', 'quantity', and 'in_fridge' (boolean)\n"
        f"- steps: list of detailed step-by-step cooking instructions (YOU MUST include exact times for actions, e.g., 'cook for 5 minutes', 'boil for 10 mins')\n"
        f"- tips: 1-2 pro cooking tips\n"
        f"- missing_ingredients: list of items the user needs to buy\n\n"
        f"Respond ONLY in valid JSON with this structure:\n"
        f'{{"recipes": [{{"name": "...", "description": "...", '
        f'"prep_time": 10, "cook_time": 15, "servings": 2, "difficulty": "Easy", '
        f'"ingredients": [{{"item": "carrots", "quantity": "3, diced", "in_fridge": true}}], '
        f'"steps": ["Step 1...", "Step 2..."], '
        f'"tips": ["Tip 1"], '
        f'"missing_ingredients": ["soy sauce"]}}]}}'
    )
    resp = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
    )
    return resp.choices[0].message.content



# =============================================================================
# 6. AGENT LOOP – processes tool calls until the model stops or clarifies
# =============================================================================
def run_agent_loop():
    """
    Run the agent loop: call the model, handle tool calls, repeat.
    Breaks when:
      - The model returns a plain text response with no tool calls (done).
      - The model calls 'clarify' (pause and wait for user input).
      - An API error occurs (show friendly message).
    """
    MAX_ITERATIONS = 10  # safety guard against infinite loops

    for iteration in range(MAX_ITERATIONS):
        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=st.session_state.messages,
                tools=TOOLS,
            )
        except Exception as e:
            error_str = str(e).lower()
            if "rate" in error_str or "429" in error_str or "quota" in error_str:
                st.error("⚠️ **Rate limit hit — please wait a moment and try again.**")
                st.info(
                    "Groq's free tier allows ~30 requests/minute. "
                    "Wait 30 seconds and send your message again."
                )
                with st.expander("Show detailed API error"):
                    st.code(str(e))
            elif "auth" in error_str or "401" in error_str or "invalid" in error_str:
                st.error("⚠️ **Invalid API Key**")
                st.info(
                    "Your `GROQ_API_KEY` was rejected. Get a free key at "
                    "[console.groq.com/keys](https://console.groq.com/keys)."
                )
            else:
                st.error("⚠️ **Unexpected Error**")
                with st.expander("Error details"):
                    st.code(str(e))
            return False

        msg = response.choices[0].message

        # Build a clean dict with only the fields the API accepts.
        # msg.model_dump() can include extra SDK fields (refusal, annotations,
        # audio, etc.) that Groq rejects on the next request, silently
        # breaking the loop.
        clean_msg = {"role": "assistant"}
        if msg.content:
            clean_msg["content"] = msg.content
        if msg.tool_calls:
            clean_msg["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    },
                }
                for tc in msg.tool_calls
            ]
        st.session_state.messages.append(clean_msg)

        # Only display assistant text when there are NO tool calls (= final answer).
        # This prevents intermediate "I'm about to call..." messages from showing.
        if msg.content and not msg.tool_calls:
            with st.chat_message("assistant", avatar="🥕"):
                st.markdown(msg.content)

        # ----- If no tool calls, the agent is done -----
        if not msg.tool_calls:
            return

        # ----- Process each tool call -----
        should_pause = False

        for tool_call in msg.tool_calls:
            fn_name = tool_call.function.name
            fn_args = json.loads(tool_call.function.arguments)

            if fn_name == "find_recipes":
                priorities = fn_args.get("priority_ingredients", [])
                constraints = fn_args.get("constraints", [])
                result = run_find_recipes(priorities, constraints)

                st.session_state.messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": result,
                })


            elif fn_name == "clarify":
                questions = fn_args.get("questions", [])
                bullet_list = "\n".join(f"- {q}" for q in questions)
                display = f"I need a bit more info before I can pick the best recipe:\n\n{bullet_list}"

                with st.chat_message("assistant", avatar="🥕"):
                    st.markdown(display)

                # Record tool result + display in history
                st.session_state.messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": "Questions displayed to user. Awaiting their response.",
                })
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": display,
                })
                should_pause = True

            else:
                st.session_state.messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": f"Unknown tool '{fn_name}' – skipped.",
                })

        if should_pause:
            return  # pause and wait for user input

        # Small delay between iterations to avoid hitting rate limits
        if iteration < MAX_ITERATIONS - 1:
            time.sleep(0.5)


# =============================================================================
# 7. SIDEBAR
# =============================================================================
with st.sidebar:
    st.markdown("## 🥕 Waste Warrior")
    st.markdown(
        "An AI agent that helps you **cook meals** from what's already in your fridge "
        "**oldest items first**  so nothing goes to waste."
    )
    st.divider()
    st.markdown("### How to use")
    st.markdown(
        "1. Type your fridge contents\n"
        "2. Mention dates or how old items are\n"
        "3. Add any dietary preferences\n"
        "4. Let the agent do the rest!"
    )
    st.divider()
    st.markdown("### Example prompts")
    st.code("3 carrots (5 days old), half cabbage, leftover chicken, 4 eggs", language=None)
    st.code("Tomatoes expiring tomorrow, rice, onions – I'm vegetarian", language=None)
    st.divider()

    # Reset conversation button
    if st.button("🗑️ New conversation", use_container_width=True):
        st.session_state.messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        st.rerun()

    st.caption("Powered by Llama 3.3 70B on Groq (FREE)")


# =============================================================================
# 8. MAIN CHAT UI
# =============================================================================
# Hero banner
st.markdown("""
<div class="hero-banner">
    <h1>🥕 Waste Warrior</h1>
    <p>Tell me what's in your fridge and I'll rescue it from the bin —
    oldest items first. Let's cook something amazing and save the planet 🌍</p>
</div>
""", unsafe_allow_html=True)

# Initialise conversation state
if "messages" not in st.session_state:
    st.session_state.messages = [{"role": "system", "content": SYSTEM_PROMPT}]

# Render chat history (skip system & tool messages for a clean UI)
is_final_recipe = False
for msg in st.session_state.messages:
    role = msg.get("role")
    content = msg.get("content")
    if role == "user":
        with st.chat_message("user"):
            st.markdown(content)
        is_final_recipe = False
    elif role == "assistant" and content:
        with st.chat_message("assistant", avatar="🥕"):
            st.markdown(content)
        # If the assistant message doesn't have tool calls and looks like a recipe
        if not msg.get("tool_calls") and "🍽️" in content:
            is_final_recipe = True
        else:
            is_final_recipe = False

dislike_button = False
if is_final_recipe:
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        dislike_button = st.button("🔄 I didn't like this, find another recipe", use_container_width=True)

# Chat input
user_input = st.chat_input("What's in your fridge? e.g. 3 carrots (5 days old), leftover chicken, eggs…")

if user_input or dislike_button:
    if dislike_button:
        prompt_text = "I didn't like this recipe. Please find another completely different recipe using the same ingredients."
    else:
        prompt_text = user_input

    # Display and store user message
    st.session_state.messages.append({"role": "user", "content": prompt_text})
    with st.chat_message("user"):
        st.markdown(prompt_text)

    # Run the agent loop
    with st.spinner("Waste Warrior is thinking… 🍳"):
        success = run_agent_loop()

    # Rerun to refresh the UI cleanly and display the button,
    # BUT only if there was no API error (so the error message stays visible)
    if success is not False:
        st.rerun()
