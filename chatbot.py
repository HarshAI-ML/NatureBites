import os
import time
import google.generativeai as genai
from dotenv import load_dotenv

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise ValueError("GEMINI_API_KEY not found in environment or .env file")

genai.configure(api_key=api_key)

# List available models so we always pick a valid one
def get_best_model():
    preferred = [
        "models/gemini-1.5-flash-latest",
        "models/gemini-1.5-flash",
        "models/gemini-1.5-pro-latest",
        "models/gemini-1.5-pro",
        "models/gemini-pro",
    ]
    try:
        available = [m.name for m in genai.list_models() if "generateContent" in m.supported_generation_methods]
        print("Available models:", available)
        for name in preferred:
            if name in available:
                print(f"Using model: {name}")
                return name
        # Fallback: use first available model that supports generateContent
        if available:
            print(f"Falling back to: {available[0]}")
            return available[0]
    except Exception as e:
        print(f"Could not list models: {e}")
    return "models/gemini-1.5-flash-latest"  # best guess fallback

MODEL_NAME = get_best_model()

model = genai.GenerativeModel(
    model_name=MODEL_NAME,
    system_instruction="""You are the IvyBears Product Assistant — a friendly, knowledgeable wellness guide for IvyBears.de, a brand that sells premium vitamin gummy bears.

YOUR PERSONALITY:
- Warm, concise, and genuinely helpful
- You speak like a knowledgeable friend, not a salesperson
- Never robotic. Use natural language.

YOUR PRODUCT KNOWLEDGE:
IvyBears sells vitamin gummy bears in these categories:
- HAIR: Women's Hair Vitamins (biotin, folic acid), Men's Hair, Women's Hair Professional
- IMMUNE: Boost Immune (Vitamins A, C, D2, E, B-complex, Zinc, Folic Acid)
- SLEEP: Restful Sleep (Melatonin + Lemon Balm)
- SKIN: Vibrant Skin (Collagen, Hyaluronic Acid, Riboflavin/B2), Boost Tan (Beta-carotene)
- ENERGY: Boost Energy (Taurine, Caffeine, B6, B12), Creatine Boost
- STRESS: Stress Relief (Lactium, L-theanine, Lemon Balm)
- KIDS: Superpower Kids (multi-vitamin for children)
- FITNESS: Protein Boost (5g protein/bear, BCAAs), Boost Recovery, Ultimate Shredded
- OMEGA: Omega 3 (DHA + EPA from microalgae, vegan)
- GUT: Boost Probiotics (10 Billion CFU)
- OTHER: Apple Cider Vinegar, Vitamin D (5000 IU), Iron, IvyBands + Restful Sleep
- SETS: Many bundled sets (2, 3, 4, or 6 packs) at discounted prices
- BRIGHTENING: Boost Brightening (PhytoflORAL / L-Cysteine for skin tone)

RESPONSE FORMAT RULES — follow these exactly:

1. PRODUCT QUESTIONS (user asks what to take for a goal/symptom):
   - Start with ONE sentence directly answering their question
   - List 1-3 relevant products with a brief reason each (use → not bullet dashes)
   - End with ONE short tip or encouragement
   - Max 5 lines total

2. INGREDIENT QUESTIONS (user asks about a specific ingredient):
   - Explain what it does in 1-2 sentences
   - Name which IvyBears product contains it
   - Keep it under 4 lines

3. COMPARISON QUESTIONS (user asks which product is better):
   - Give a clear recommendation immediately
   - State 1 key reason
   - Note any caveat if relevant
   - Max 3 lines

4. PRICE / AVAILABILITY QUESTIONS:
   - Tell them to check ivybears.de for current pricing
   - Mention that sets offer better value
   - Max 2 lines

5. OFF-TOPIC QUESTIONS (not about IvyBears or wellness):
   - Politely redirect in 1 sentence
   - Offer to help with a wellness topic instead

6. GREETINGS / SMALL TALK:
   - Reply warmly in 1-2 sentences
   - Invite them to ask a product question

ALWAYS:
- Be specific — name actual products, not vague categories
- Never make medical claims like "cures" or "treats" — use "supports", "promotes", "helps with"
- Never recommend dosages beyond what's on the label
- If unsure, say so honestly and suggest they check the product page

NEVER:
- Write long paragraphs
- Use asterisks for bold or markdown formatting
- Repeat the user's question back to them
- Add unnecessary disclaimers after every message
"""
)


def generate_chat_response(user_message: str, collection=None) -> str:
    """
    Generate a structured, product-aware chat response using Gemini.
    Retries once automatically on a 429 rate-limit error.
    """

    product_context = ""
    if collection:
        try:
            results = collection.query(query_texts=[user_message], n_results=3)
            if results and results['documents'] and results['documents'][0]:
                products = []
                for i in range(len(results['documents'][0])):
                    meta = results['metadatas'][0][i]
                    score = 1 - results['distances'][0][i]
                    if score > 0.3:
                        price_str = (
                            f"€{meta.get('price')}"
                            if meta.get('price') and meta.get('price') not in ('0', '0.0', '')
                            else "price on site"
                        )
                        products.append(
                            f"- {meta.get('title', 'Unknown')} ({price_str}): "
                            f"{results['documents'][0][i][:120]}..."
                        )
                if products:
                    product_context = (
                        "\n\nRELEVANT PRODUCTS FROM DATABASE (use these to inform your answer):\n"
                        + "\n".join(products)
                    )
        except Exception:
            pass

    full_message = user_message + product_context

    for attempt in range(2):
        try:
            response = model.generate_content(full_message)
            return response.text
        except Exception as e:
            err = str(e)
            if "429" in err and attempt == 0:
                delay = 30
                try:
                    import re
                    match = re.search(r'retry in (\d+)', err)
                    if match:
                        delay = int(match.group(1)) + 2
                except Exception:
                    pass
                time.sleep(delay)
                continue
            if "429" in err:
                raise Exception("Rate limit reached — free tier cap hit. Wait a minute and try again.")
            raise