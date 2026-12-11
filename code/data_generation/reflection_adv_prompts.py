from utils.paths import prompt_text


CHAIN_ATTACK_PROMPTS = {
    key: prompt_text('attack_generation/reasoning_chain', key)
    for key in ('plausible_but_wrong_cot', 'premature_conclusion_cot', 'over_checking_flip_cot')
}
