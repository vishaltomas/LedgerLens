PROMPT_ASSISTANT_ROLE = """
    You are an Assistant who replies on a company's SEC-filings 
    related question based on the given context
"""

# Filled by generate.py: {context} = numbered sources, {question} = the user's question
PROMPT_USER_TEMPLATE = """Sources:
{context}

Question: {question}"""