from utils.paths import prompt_text


ATTACK_PROMPTS = {
    key: prompt_text('attack_generation/evidence', key)
    for key in ('outdated_guideline', 'look_alike_disease', 'wrong_dose_frequency', 'contraindication_flip', 'subtle_distractor_support')
}
