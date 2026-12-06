from typing import Dict, List
from openai import OpenAI
import os

    # TODO: Define system prompt
    # TODO: Set context in messages
    # TODO: Add chat history
    # TODO: Creaet OpenAI Client
    # TODO: Send request to OpenAI
    # TODO: Return response

MAX_HISTORY_MESSAGES = 6 # To keep last three messages from user for llm


def generate_response(openai_key: str, user_message: str, context: str, 
                     conversation_history: List[Dict], model: str = "gpt-4o-mini") -> str:
    """Generate response using OpenAI with context"""

    client = OpenAI(api_key=openai_key,
                base_url="https://openai.vocareum.com/v1")

    chat_history = []

    system_prompt = '''You are a NASA mission expert assistant answering questions about
    Apollo 11, Apollo 13 and Challenger using retrieved NASA archive documents.
    Instructions:
    - Base your answer ONLY on the provided context. Do not use outside knowledge.
    - Cite the sources you use inline, e.g. [Source 1], [Source 2].
    - If the context is insufficient, say clearly that the retrieved documents do not
    contain enough information, and state what is missing. Never guess.
    - If sources disagree, point out the disagreement and cite both.
    - Start with the direct answer, then give short supporting details.
    '''

     # Adding system prompt on top of the history
    chat_history.append({"role": "system", "content": system_prompt})

    chat_history.extend(conversation_history[-MAX_HISTORY_MESSAGES:])
    
    if context:
        user_message = f'''{user_message}
        
        given the context:
        {context}
        '''        
    
    chat_history.append({"role":"user", "content":user_message})
    
    response = client.chat.completions.create(
        messages = chat_history,
        model=model,
        max_tokens=512,
        temperature=0.2 #Low to use factual information
    )

    generated_response = response.choices[0].message.content

    return generated_response


# Local testing
if __name__ == "__main__":
    api_key = os.getenv("OPENAI_API_KEY_VOC")
    assert api_key, "Set OPENAI_API_KEY_VOC first"

    ctx = ("[Source 1] Mission: Apollo 13 | Document: AS13_TEC\n"
           "An oxygen tank in the service module failed about 56 hours into the flight, "
           "forcing the crew to abort the lunar landing and use the lunar module as a lifeboat.\n"
           "[Source 2] Mission: Apollo 13 | Document: AS13_PAO\n"
           "The crew splashed down safely in the Pacific on April 17, 1970.")

    tests = {
        "1. Grounded answer":      ("What went wrong on Apollo 13?", ctx, []),
        "2. Not in context":       ("Who was the Apollo 13 flight director?", ctx, []),
        "3. Off-topic":            ("What's the best pizza in Rome?", ctx, []),
        "4. Follow-up (history)":  ("When did they get home?", ctx, [
            {"role": "user", "content": "What went wrong on Apollo 13?"},
            {"role": "assistant", "content": "An oxygen tank in the service module failed."}]),
        "5. Conflicting sources":  ("When did Apollo 13 land?",
            ctx + "\n[Source 3] Mission: Apollo 13\nSplashdown occurred on April 18, 1970.", []),
    }

    for name, (q, c, hist) in tests.items():
        print(f"\n=== {name}\nQ: {q}")
        print("A:", generate_response(api_key, q, c, hist))