import json
from openai import OpenAI
import os

client = OpenAI(api_key=os.environ['GROQ_API_KEY'], base_url='https://api.groq.com/openai/v1')

messages = [
    {'role': 'user', 'content': '3 carrots'},
    {'role': 'assistant', 'content': None, 'tool_calls': [{'id': 'call_1', 'type': 'function', 'function': {'name': 'clarify', 'arguments': '{"questions": ["Which is oldest?"]}'}}]},
    {'role': 'tool', 'tool_call_id': 'call_1', 'content': 'Questions displayed.'},
    {'role': 'assistant', 'content': 'Which is oldest?'},
    {'role': 'user', 'content': 'carrots'}
]

try:
    r = client.chat.completions.create(model='llama-3.3-70b-versatile', messages=messages)
    print('SUCCESS', r.choices[0].message.content)
except Exception as e:
    print('ERROR:', e)
