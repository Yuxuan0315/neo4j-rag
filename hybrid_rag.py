from KG_rag import generate_cypher, run_cypher, kg_query
from vector_search import vector_retrieve, detect_lang, generate_answer, OPENAI_API_KEY
from langchain_openai import ChatOpenAI
from typing import Dict, List, Tuple
import json


# ============ 可验证的 KG 决策 ============
class KGDecisionMaker:
    """KG 决策器 - 所有决策过程可追溯"""
    # 意图分类规则（可验证）
    INTENT_RULES = {
        "scholarship": {
            "keywords": ["奨学金", "学費", "免除", "scholarship", "tuition", "fee"],
            "cypher_template": "MATCH (p:Page) WHERE p.category CONTAINS '学费' OR p.category CONTAINS '奖学金' RETURN p.description",
            "need_vector": True,  # 需要向量补充细节
            "reason": "奖学金信息需要结构化数据+详细说明"
        },
        "department": {
            "keywords": ["学部", "専攻", "研究科", "department", "faculty", "学科"],
            "cypher_template": "MATCH (p:Page) WHERE p.category CONTAINS '学部' RETURN p.description",
            "need_vector": True,
            "reason": "专业信息KG提供结构,向量库补充课程详情"
        },
        "graduate": {
            "keywords": ["大学院", "研究生", "修士", "博士", "graduate", "master", "phd"],
            "cypher_template": "MATCH (p:Page) WHERE p.category CONTAINS '大学院' RETURN p.description",
            "need_vector": True,
            "reason": "研究生项目需要KG结构+向量库招生详情"
        },
        "research": {
            "keywords": ["研究", "研究室", "教授", "research", "lab", "professor"],
            "cypher_template": "MATCH (p:Page) WHERE p.category CONTAINS '研究' RETURN p.description",
            "need_vector": True,
            "reason": "研究信息KG提供框架,向量库补充具体项目"
        },
        "transportation": {
            "keywords": ["怎么走", "怎么去", "路线", "交通", "how to get", "direction", "到"],
            "cypher_template": """
                MATCH p=shortestPath(
                    (a:Station)-[*]-(b:Campus)
                )
                RETURN p
            """,
            "need_vector": False,  # 路线查询KG就够了
            "reason": "交通路线是结构化数据,KG可直接返回最短路径"
        },
        "medical": {
            "keywords": ["病院", "クリニック", "clinic", "hospital", "医疗", "看病"],
            "cypher_template": "MATCH (p:Page) WHERE p.category CONTAINS '医疗' RETURN p.description",
            "need_vector": True,
            "reason": "医疗机构需要KG位置信息+向量库服务详情"
        },
        "housing": {
            "keywords": ["寮", "住んでいる", "dormitory", "housing", "賃貸"],
            "cypher_template": "MATCH (p:Page) WHERE p.category CONTAINS '住宿' RETURN p.description",
            "need_vector": True,
            "reason": "住房信息KG提供概览,向量库补充申请流程"
        }
    }

    def __init__(self):
        self.decision_log = []

    def classify_intent(self, question: str) -> Tuple[str, List[str], float]:
        """
        意图分类 - 返回 (意图, 匹配关键词, 置信度)
        置信度 = 匹配关键词数 / 总关键词数
        """
        question_lower = question.lower()
        best_intent = "general"
        best_matches = []
        best_score = 0.0

        for intent, rule in self.INTENT_RULES.items():
            matches = [kw for kw in rule["keywords"] if kw.lower() in question_lower]
            if matches:
                score = len(matches) / len(rule["keywords"])
                if score > best_score:
                    best_score = score
                    best_intent = intent
                    best_matches = matches

        return best_intent, best_matches, best_score

    def decide(self, question: str) -> Dict:
        """
        主决策函数 - 返回完整的可验证决策结果

        Returns:
            {
                "intent": 意图类型,
                "matched_keywords": 匹配的关键词列表,
                "confidence": 置信度分数,
                "cypher": 使用的查询语句,
                "kg_results": KG原始结果,
                "kg_context": KG上下文文本,
                "need_vector": 是否需要向量检索,
                "vector_strategy": 向量检索策略,
                "decision_reason": 决策理由,
                "timestamp": 决策时间戳
            }
        """
        import datetime

        # Step 1: 意图分类
        intent, matches, confidence = self.classify_intent(question)

        # Step 2: 获取决策规则
        if intent in self.INTENT_RULES:
            rule = self.INTENT_RULES[intent]
            need_vector = rule["need_vector"]
            reason = rule["reason"]
        else:
            need_vector = True  # 通用问题默认需要向量
            reason = "未匹配特定意图,使用向量库全局检索"

        # Step 3: 执行 KG 查询
        kg_result = kg_query(question)

        # Step 4: 决定向量检索策略
        vector_strategy = self._decide_vector_strategy(
            intent,
            len(kg_result["results"]),
            confidence
        )

        # Step 5: 构建决策结果
        decision = {
            "intent": intent,
            "matched_keywords": matches,
            "confidence": round(confidence, 3),
            "cypher": kg_result["cypher"],
            "kg_results": kg_result["results"],
            "kg_result_count": len(kg_result["results"]),
            "kg_context": kg_result["context"],
            "need_vector": need_vector,
            "vector_strategy": vector_strategy,
            "decision_reason": reason,
            "timestamp": datetime.datetime.now().isoformat()
        }

        # 记录日志
        self.decision_log.append(decision)

        return decision

    def _decide_vector_strategy(self, intent: str, kg_count: int, confidence: float) -> Dict:
        """
        决定向量检索策略

        Returns:
            {
                "mode": "mixed" | "txt" | "all" | "none",
                "k": 检索数量,
                "reason": 策略原因
            }
        """
        # 策略 1: 如果是交通路线且KG有结果,不需要向量
        if intent == "transportation" and kg_count > 0:
            return {
                "mode": "none",
                "k": 0,
                "reason": "KG已返回完整路径,无需向量补充"
            }

        # 策略 2: 如果KG结果充足且置信度高,少量向量补充
        if kg_count >= 3 and confidence > 0.5:
            return {
                "mode": "mixed",
                "k": 4,
                "reason": "KG信息充足,向量库少量补充细节"
            }

        # 策略 3: 如果KG结果不足,大量向量检索
        if kg_count < 3:
            return {
                "mode": "mixed",
                "k": 8,
                "reason": "KG信息不足,向量库主要检索"
            }

        # 策略 4: 默认混合策略
        return {
            "mode": "mixed",
            "k": 6,
            "reason": "标准混合检索策略"
        }

    def print_decision(self, decision: Dict):
        """美化打印决策过程"""
        print("\n" + "=" * 60)
        print("【KG 决策验证报告】")
        print("=" * 60)
        print(f"问题意图: {decision['intent']}")
        print(f"匹配关键词: {', '.join(decision['matched_keywords'])}")
        print(f"置信度: {decision['confidence']:.1%}")
        print(f"\nCypher 查询:\n{decision['cypher'][:100]}...")
        print(f"\nKG 结果数: {decision['kg_result_count']}")

        # 安全处理 kg_results（可能是 Path 对象或字符串）
        if decision['kg_results']:
            first_result = decision['kg_results'][0]
            if isinstance(first_result, str):
                sample = first_result[:80]
            else:
                sample = str(first_result)[:80]
            print(f"KG 样例: {sample}...")
        else:
            print(f"KG 样例: (无)")

        print(f"\n是否需要向量: {decision['need_vector']}")
        print(f"向量策略: {decision['vector_strategy']}")
        print(f"\n决策理由: {decision['decision_reason']}")
        print("=" * 60 + "\n")


# ============ 混合检索执行器 ============
def execute_hybrid_retrieval(question: str, decision: Dict) -> Dict:
    """
    根据KG决策执行混合检索

    Returns:
        {
            "kg_context": KG上下文,
            "vector_docs": 向量检索文档,
            "sources": 来源列表,
            "retrieval_stats": 检索统计
        }
    """
    kg_context = decision["kg_context"]
    vector_docs = []

    # 根据决策执行向量检索
    if decision["need_vector"]:
        strategy = decision["vector_strategy"]
        if strategy["mode"] != "none":
            vector_docs = vector_retrieve(
                question,
                k=strategy["k"],
                mode=strategy["mode"]
            )

    # 提取来源
    sources = list(set(
        doc.metadata.get("source", "未知") for doc in vector_docs
    ))

    # 统计信息
    stats = {
        "kg_chars": len(kg_context),
        "vector_docs_count": len(vector_docs),
        "vector_chars": sum(len(doc.page_content) for doc in vector_docs),
        "total_sources": len(sources)
    }

    return {
        "kg_context": kg_context,
        "vector_docs": vector_docs,
        "sources": sources,
        "retrieval_stats": stats
    }


# ============ 融合生成 ============
def hybrid_generate(question: str, kg_context: str, vector_docs: list,
                    decision: Dict) -> str:
    """
    融合 KG 和 Vector 信息，生成最终回答
    """
    target_lang = detect_lang(question)

    # 构建上下文
    context_parts = []

    # KG 信息（如果有）
    if kg_context:
        context_parts.append("=== 知识图谱信息（结构化） ===")
        context_parts.append(kg_context[:2000])

    # Vector 信息（如果有）
    if vector_docs:
        context_parts.append("\n=== 详细文档信息 ===")
        for i, doc in enumerate(vector_docs[:5], 1):
            source = doc.metadata.get("source", "未知")
            context_parts.append(f"[{i}] 来源:{source}\n{doc.page_content[:600]}")

    full_context = "\n".join(context_parts)

    # 如果没有任何信息
    if not full_context.strip():
        return f"抱歉,我在知识库中没有找到关于「{question}」的相关信息。"

    # 生成回答
    system_msg = f"""你是留学生支援助手。请根据给定资料作答。

要求:
1. 优先使用知识图谱的结构化信息
2. 用详细文档补充具体细节
3. 如果资料不足，明确说明
4. 务必用 {target_lang} 回答
5. 保持简明准确，避免冗余

决策上下文: {decision['decision_reason']}
"""

    user_msg = f"""问题: {question}

资料:
{full_context}

请回答:"""

    llm = ChatOpenAI(api_key=OPENAI_API_KEY, model="gpt-4o-mini", temperature=0.2)
    resp = llm.invoke([
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_msg}
    ])
    return resp.content


# ============ 主接口 ============
def ask(question: str, mode: str = "hybrid", verbose: bool = True) -> str:
    """
    主问答接口

    Args:
        question: 用户问题
        mode:
            - "hybrid": KG决策 + 向量检索（推荐）
            - "kg_only": 仅用 KG
            - "vector_only": 仅用向量
        verbose: 是否打印决策过程

    Returns:
        回答文本
    """
    if mode == "vector_only":
        # 只用向量检索
        return generate_answer(question, vector_retrieve(question, k=8))

    elif mode == "kg_only":
        # 只用 KG
        kg_result = kg_query(question)
        decision = {"decision_reason": "仅使用KG模式"}
        return hybrid_generate(question, kg_result["context"], [], decision)

    else:
        # 混合模式 - 完整可验证流程

        # Step 1: KG 决策（可验证）
        decision_maker = KGDecisionMaker()
        decision = decision_maker.decide(question)

        if verbose:
            decision_maker.print_decision(decision)

        # Step 2: 执行混合检索
        retrieval = execute_hybrid_retrieval(question, decision)

        if verbose:
            print("【检索执行结果】")
            print(f"  KG 上下文长度: {retrieval['retrieval_stats']['kg_chars']} 字符")
            print(f"  向量文档数: {retrieval['retrieval_stats']['vector_docs_count']}")
            print(f"  向量内容长度: {retrieval['retrieval_stats']['vector_chars']} 字符")
            print(f"  信息来源: {retrieval['sources']}")
            print("=" * 60 + "\n")

        # Step 3: 融合生成
        answer = hybrid_generate(
            question,
            retrieval["kg_context"],
            retrieval["vector_docs"],
            decision
        )

        return answer
# ========= Adapter API entry =========
def answer(question: str, mode: str = "mixed") -> str:
    """
    Unified entry point for adapter_api / chat_app
    """
    # adapter_api / 前端用的是 mixed，这里映射到你的 hybrid
    if mode == "mixed":
        mode = "hybrid"

    return ask(question, mode=mode, verbose=False)

# ============ 批量测试工具 ============
def batch_test(questions: List[str], save_log: bool = True):
    """批量测试并保存决策日志"""
    results = []

    for q in questions:
        print(f"\n{'=' * 70}")
        print(f"【问题】{q}")
        print('=' * 70)

        answer = ask(q, mode="hybrid", verbose=True)

        print(f"【回答】\n{answer}")
        print('=' * 70)

        results.append({
            "question": q,
            "answer": answer
        })

    if save_log:
        with open("decision_log.json", "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print("\n决策日志已保存到 decision_log.json")

    return results


# ============ 测试 ============
if __name__ == "__main__":
    test_questions = [
        "奖学金申请条件是什么？"

    ]

    batch_test(test_questions)