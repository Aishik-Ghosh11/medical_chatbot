from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableLambda

from src.prompt import PROMPT_TEMPLATE


def test_prompt_is_compatible_with_the_lcel_chain():
    """Guards against prompt variables drifting away from the chain contract."""
    retriever = RunnableLambda(
        lambda _: [Document(page_content="Paracetamol treats mild pain.")]
    )
    llm = RunnableLambda(lambda prompt: f"echo:{prompt.to_string()[:40]}")

    chain = create_retrieval_chain(
        retriever,
        create_stuff_documents_chain(
            llm,
            PromptTemplate(
                template=PROMPT_TEMPLATE, input_variables=["context", "input"]
            ),
        ),
    )

    result = chain.invoke({"input": "What treats mild pain?"})
    assert result["answer"].startswith("echo:")
    assert result["context"][0].page_content == "Paracetamol treats mild pain."
