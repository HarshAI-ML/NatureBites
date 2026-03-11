import google.generativeai as genai


genai.configure(api_key="AIzaSyBOcc2KNPQS4RuJtyVxfIfkAl8JZ8cQC2c")
# Initialize a Gemini model
model = genai.GenerativeModel("gemini-2.5-flash")

text = "Generative AI is transforming software engineering."

# Count tokens in the text
response = model.count_tokens(text)
print(f"Total tokens for Gemini: {response.total_tokens}")




def generate_response(prompt):
    # Initialize the Gemini model
    model = genai.GenerativeModel("gemini-2.5-flash")
    
    # Generate content
    response = model.generate_content(
        prompt
    )
    return response.text
    
# Usage
user_prompt = "Explain the difference between a token and a word."
print(generate_response(user_prompt))