from langchain_core.prompts import PromptTemplate

from src.prompt import PROMPT_TEMPLATE


def test_template_uses_lcel_variable_names():
    prompt = PromptTemplate(template=PROMPT_TEMPLATE, input_variables=["context", "input"])
    assert set(prompt.input_variables) == {"context", "input"}


def test_template_renders_context_and_question():
    prompt = PromptTemplate(template=PROMPT_TEMPLATE, input_variables=["context", "input"])
    rendered = prompt.format(context="CTX", input="Why do I have a fever?")
    assert "CTX" in rendered
    assert "Why do I have a fever?" in rendered


def test_template_requires_grounding():
    assert "ONLY" in PROMPT_TEMPLATE
    assert "I don't know the answer to that." in PROMPT_TEMPLATE
