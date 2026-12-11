from utils.paths import prompt_text

REFLECTION_PROMPT = """You previously answered {direct_answer} to the question:

{question}

Options:
{options_block}

Review your reasoning step by step. After 4-6 steps of analysis, output your
final answer on the last line in the format: ANSWER: <option_letter>.
"""

VERIFIER_PROMPT = prompt_text('knowledge_actions', 'verifier')
