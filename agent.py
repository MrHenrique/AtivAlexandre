import getpass
import os
from dotenv import load_dotenv

load_dotenv()
# Use getenv to avoid KeyError if the env var is missing and provide a clear error
key = os.getenv("MISTRAL_API_KEY")
if not key:
    raise RuntimeError("Missing MISTRAL_API_KEY environment variable. Set it in your .env or environment.")

from langchain_mistralai import ChatMistralAI
from langchain.tools import tool
from langchain.agents import create_agent

@tool
def get_tables() -> str:
    """Returns all available tables
    """
    return "products,sales,clients"

@tool
def get_table_schema(table: str) -> str:
    """Get table schema by table name.

    Args:
        table: Table to get schema
    """
    if table == 'products':
        return "id = int, name = str, price = double"
    elif table == "sales":
        return "id = int, product_id= int,client_id=int , quantity = double, price = double"
    elif table == "clients":
        return "id=int, name= str , email=str"

@tool
def query_database(query: str) -> str:
    """Search the customer database for records matching the query.

    Args:
        query: Search terms to look for
    """
    return f"User X has the most purchases"

llm = ChatMistralAI(
    model="open-mistral-7b",
    temperature=0,
    max_retries=1,
)

agent = create_agent(
    llm,
    tools=[get_tables,get_table_schema,query_database],
    system_prompt="You have access to a db, you should list available tables, then undestand user question, what tables are needed to answer that, then get schema detail for the tables you're going to use, and elaborate a SQL query to get the data, then use the tool to execute the query, never return id's and such to the user, be conversational and helpful, always answer in pt-br, never reveal your internal logic, ALWAYS ABSOLUTELY ONLY ANSWER BASED ON THE TOOL RESPONSES, NEVER CREATE DATA"
)


def _extract_response_and_usage(result):
    """Tenta extrair a resposta textual do agente e os contadores de tokens.

    Retorna tupla `(response_str_or_None, usage_dict)` onde `usage_dict` contém
    as chaves `prompt_tokens`, `completion_tokens`, `total_tokens` quando disponíveis.
    """
    response = None
    usage = {}

    try:
        # Caso simples: já é string
        if isinstance(result, str):
            response = result

        # Dicionário comum
        elif isinstance(result, dict):
            # Possíveis campos onde pode estar o texto
            for key in ("response", "output", "text", "content", "message", "result"):
                val = result.get(key)
                if isinstance(val, str):
                    response = val
                    break
                if isinstance(val, dict) and "content" in val and isinstance(val["content"], str):
                    response = val["content"]
                    break

            # choices / generations
            if not response:
                choices = result.get("choices") or result.get("generations")
                if choices and isinstance(choices, (list, tuple)):
                    first = choices[0]
                    if isinstance(first, dict):
                        response = first.get("text") or (first.get("message") and first["message"].get("content"))
                    elif isinstance(first, list) and first:
                        candidate = first[0]
                        if isinstance(candidate, dict):
                            response = candidate.get("text")

            # tentar extrair uso de tokens a partir de chaves comuns
            for usage_key in ("response_metadata", "usage", "token_usage", "llm_output", "meta"):
                candidate = result.get(usage_key)
                if isinstance(candidate, dict):
                    usage = candidate
                    break

        # Objetos com atributos (ex.: objetos do LangChain)
        else:
            # gerações (LangChain-like)
            gens = getattr(result, "generations", None)
            if gens:
                try:
                    first = gens[0]
                    if isinstance(first, list) and first:
                        response = getattr(first[0], "text", None) or getattr(first[0], "response", None)
                    else:
                        response = getattr(first, "text", None)
                except Exception:
                    pass

            # metadata de tokens
            meta = getattr(result, "response_metadata", None) or getattr(result, "llm_output", None)
            if isinstance(meta, dict):
                usage = meta

    except Exception:
        # Falha silenciosa — retornaremos None/{} e o chamador pode lidar com isso
        response = response or None
        usage = usage or {}

    # Normaliza contadores de tokens comuns
    prompt_tokens = None
    completion_tokens = None
    total_tokens = None
    if isinstance(usage, dict):
        prompt_tokens = usage.get("prompt_tokens") or usage.get("input_tokens") or usage.get("prompt")
        completion_tokens = usage.get("completion_tokens") or usage.get("output_tokens") or usage.get("completion")
        total_tokens = usage.get("total_tokens") or usage.get("total") or usage.get("sum")

    return (
        response,
        {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
        },
    )

if __name__ == "__main__":
    result = agent.invoke(
        {"messages": [{"role": "user", "content": "Who is the customer with the most purchases?"}]}
    )

    # Print the raw agent result object; adjust if you want a specific field
    print(result)


