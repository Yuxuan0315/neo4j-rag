
import os
from neo4j import GraphDatabase
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

# ============ 配置 ============
OPENAI_API_KEY = ""


OPENAI_BASE_URL = None

os.environ["OPENAI_API_KEY"] =""

# 创建 LLM（根据是否有代理）
if OPENAI_BASE_URL:
    llm = ChatOpenAI(temperature=0, base_url=OPENAI_BASE_URL)
else:
    llm = ChatOpenAI(temperature=0)

NEO4J_URI = "bolt://localhost:7687"
NEO4J_USER = "neo4j"
NEO4J_PASSWORD = ""
NEO4J_DB = "neo4j"

def generate_cypher(question: str) -> str:
    """根据问题生成 Cypher 查询语句"""
    if "奖学金" in question:
        return "MATCH (p:Page) WHERE p.category CONTAINS '学费' OR p.category CONTAINS '奖学金' RETURN p.description"
    elif "学部" in question or "专业" in question:
        return "MATCH (p:Page) WHERE p.category CONTAINS '学部' RETURN p.description"
    elif "大学院" in question:
        return "MATCH (p:Page) WHERE p.category CONTAINS '大学院' RETURN p.description"
    elif "研究" in question:
        return "MATCH (p:Page) WHERE p.category CONTAINS '研究' RETURN p.description"
    elif "怎么走" in question or "怎么去" in question or "到京田辺" in question:
        return """
        MATCH p=shortestPath(
            (a:Station {name: '京都'})-[*]-(b:Campus {name: '京田辺キャンパス'})
        )
        RETURN p
        """
    else:
        return "MATCH (p:Page) RETURN p.description LIMIT 10"


def run_cypher(cypher_query: str) -> list:
    """执行 Cypher 查询并返回结果"""
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
    results = []

    with driver.session() as session:
        cypher_results = session.run(cypher_query)
        for record in cypher_results:
            if "p" in record:  # 如果是路径对象
                path = record["p"]
                names = [node["name"] for node in path.nodes if "name" in node]
                readable_path = " → ".join(names)
                results.append(f"推荐路线：{readable_path}")
            else:
                value = record.values()[0]
                if value:
                    results.append(value)

    driver.close()
    return results


def kg_query(question: str) -> dict:
    """
    KG 查询接口 - 供外部调用
    返回: {"cypher": 查询语句, "results": 结果列表, "context": 上下文文本}
    """
    cypher_query = generate_cypher(question)
    raw_data = run_cypher(cypher_query)
    context_text = "\n".join(
        x["content"] if isinstance(x, dict) and "content" in x else str(x)
        for x in raw_data
    )
    return {
        "cypher": cypher_query,
        "results": raw_data,
        "context": context_text
    }


def simple_split_text(text: str, chunk_size: int = 2000) -> list:
    """简单文本分块"""
    if not text:
        return []
    chunks = []
    lines = text.split("\n")
    current_chunk = ""
    for line in lines:
        if len(current_chunk) + len(line) < chunk_size:
            current_chunk += line + "\n"
        else:
            if current_chunk:
                chunks.append(current_chunk.strip())
            current_chunk = line + "\n"
    if current_chunk:
        chunks.append(current_chunk.strip())
    return chunks if chunks else [text]


def kg_answer(question: str) -> str:
    """
    完整的 KG 问答流程
    """
    cypher_query = generate_cypher(question)
    if not cypher_query:
        return "暂不支持该问题。"

    raw_data = run_cypher(cypher_query)
    if not raw_data:
        return "未找到相关信息。"

    context_text = "\n".join(
        x["content"] if isinstance(x, dict) and "content" in x else str(x)
        for x in raw_data
    )

    # 分块
    texts = simple_split_text(context_text, chunk_size=2000)
    docs = [Document(page_content=t) for t in texts]

    # 向量化检索
    if OPENAI_BASE_URL:
        embeddings = OpenAIEmbeddings(model="text-embedding-3-small", base_url=OPENAI_BASE_URL)
    else:
        embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    vectorstore = FAISS.from_documents(docs, embeddings)

    # 检索相关文档
    relevant_docs = vectorstore.similarity_search(question, k=3)
    context = "\n".join([doc.page_content for doc in relevant_docs])

    # 用 LLM 生成回答
    prompt = f"""根据以下信息回答问题。如果信息不足，请说明。

问题：{question}

相关信息：
{context}

请回答："""

    response = llm.invoke(prompt)
    answer_text = response.content if hasattr(response, "content") else str(response)

    # 翻译成用户语言
    translated = llm.invoke(
        f"""请把下面回答翻译成与用户问题同语言：
用户问题：{question}
回答：{answer_text}
"""
    )
    return translated.content if hasattr(translated, "content") else str(translated)


# ============ 测试 ============
if __name__ == "__main__":
    question = "从京都站到京田边校区怎么走"
    print("问题:", question)
    print("回答:", kg_answer(question))