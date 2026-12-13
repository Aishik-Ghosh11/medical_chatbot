import sys
import types

try:
    import langchain_huggingface  # noqa: F401
except ImportError:  # keeps the unit tests runnable without torch installed
    module = types.ModuleType("langchain_huggingface")
    module.HuggingFaceEmbeddings = object
    sys.modules["langchain_huggingface"] = module
