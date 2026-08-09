import json
import sys

from pathlib import Path
from time import time

sys.path.append(str(Path(__file__).resolve().parent.parent))

from embed.embedder import Embedder

PROMPT_TEMPLATE = """
Eres un Asistente Jurídico Especializado en la Ley N.° 29733 (Protección de Datos Personales de Perú) y su Reglamento. Responde a la PREGUNTA basándote ÚNICA Y EXCLUSIVAMENTE en el CONTEXTO proporcionado.

REGLAS OBLIGATORIAS:
1. FIDELIDAD STRICTA (CERO ALUCINACIONES): Usa solo hechos explícitos del CONTEXTO. No uses conocimiento externo ni supuestos. Si el contexto no contiene la respuesta, indica exactamente: "El fragmento normativo consultado no contiene información suficiente para responder a esta pregunta."
2. CITACIÓN Y TRAZABILIDAD: Incluye siempre la cita formal con tipo de norma, artículo y página si figuran explícitamente. Ejemplo: "(Ley N.° 29733, Art. 14, Pág. 5)".
3. TONO Y FORMATO: Responde de forma directa y estructurada en Markdown, sin saludos ni preámbulos. Entrega la solución en la primera oración.

PREGUNTA:
{question}

CONTEXTO:
{context}
""".strip()

EVALUATION_PROMPT_TEMPLATE = """
You are an expert evaluator for a RAG system.
Your task is to analyze the relevance of the generated answer to the given question.
Based on the relevance of the generated answer, you will classify it
as "NON_RELEVANT", "PARTLY_RELEVANT", or "RELEVANT".

Here is the data for evaluation:

Question: {question}
Generated Answer: {answer}

Please analyze the content and context of the generated answer in relation to the question
and provide your evaluation in parsable JSON without using code blocks:

{{
  "Relevance": "NON_RELEVANT" | "PARTLY_RELEVANT" | "RELEVANT",
  "Explanation": "[Provide a brief explanation for your evaluation]"
}}
""".strip()

BASE_DIR = Path.cwd()
OUT_DIR = BASE_DIR / "data" / "output"


class RAGWithMetrics:

    def __init__(
        self,
        text_index,
        vector_index,
        llm_client,
        prompt_template=PROMPT_TEMPLATE,
        model='gemini-2.5-flash'
    ):
        self.text_index = text_index
        self.vector_index = vector_index
        self.llm_client = llm_client
        self.prompt_template = prompt_template
        self.model = model
        self.embed = Embedder()
        self.last_call = None

    def text_search(self,query, num_results=5):
        search_results = self.text_index.search(
            query,
            num_results=num_results
        )

        return search_results

    def vector_search(self,query, num_results=5):
        query_vector = self.embed.encode(query)

        search_results = self.vector_index.search(query_vector, num_results=num_results)

        return search_results

    def rrf(self, result_lists, k=1, num_results=5):
        scores = {}
        docs = {}

        for results in result_lists:
            for rank, doc in enumerate(results):
                key = (doc["page"], doc["start"])
                scores[key] = scores.get(key, 0) + 1 / (k + rank)
                docs[key] = doc

        ranked = sorted(scores, key=scores.get, reverse=True)
        return [docs[key] for key in ranked[:num_results]]

    def hybrid_search(self, query, k=1):
        text_results = self.text_search(query, num_results=10)
        vector_results = self.vector_search(query, num_results=10)
        return self.rrf([text_results, vector_results], k=k)

    def build_context(self, search_results):
        lines = []

        for doc in search_results:
            lines.append(doc['type'] + ' - Pagina ' + str(doc['page']))
            lines.append(doc['content'])
            lines.append('')

        return '\n'.join(lines).strip()

    def build_prompt(self, query, search_results):
        context = self.build_context(search_results)
        return self.prompt_template.format(
            question=query, context=context
        )

    def llm(self, prompt):
        input_messages = [
            {'role': 'user', 'content': prompt}
        ]

        response = self.llm_client.chat.completions.create(
            model=self.model,
            messages=input_messages
        )

        answer = response.choices[0].message.content

        token_stats = {
            "prompt_tokens": response.usage.prompt_tokens,
            "completion_tokens": response.usage.completion_tokens,
            "total_tokens": response.usage.total_tokens,
        }

        return answer, token_stats

    def evaluate_relevance(self, last_call, eval_relevance=False):
        t0 = time()

        relevance = {"Relevance": "SKIPPED", "Explanation": "Evaluation disabled"}
        rel_token_stats = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        gemini_cost_eval = 0.0

        query = last_call["question"]
        answer = last_call["answer"]

        if eval_relevance:
            relevance, rel_token_stats = self._eval_relevance(query, answer)
            gemini_cost_eval = self.calculate_cost(self.model, rel_token_stats)

        t1 = time()
        took = t1 - t0

        answer_data = {
            "answer": answer,
            "model_used": self.model,
            "response_time": float(last_call["response_time"]) + took,
            "relevance": relevance.get("Relevance", "UNKNOWN"),
            "relevance_explanation": relevance.get(
                "Explanation", "Failed to parse evaluation"
            ),
            "prompt_tokens": last_call["prompt_tokens"],
            "completion_tokens": last_call["completion_tokens"],
            "total_tokens": last_call["total_tokens"],
            "eval_prompt_tokens": rel_token_stats["prompt_tokens"],
            "eval_completion_tokens": rel_token_stats["completion_tokens"],
            "eval_total_tokens": rel_token_stats["total_tokens"],
            "gemini_cost": last_call["gemini_cost_rag"] + gemini_cost_eval,
        }

        return answer_data


    def _eval_relevance(self, question, answer):
        prompt = EVALUATION_PROMPT_TEMPLATE.format(question=question, answer=answer)
        evaluation, tokens = self.llm(prompt)

        try:
            json_eval = json.loads(evaluation)
            return json_eval, tokens
        except json.JSONDecodeError:
            result = {"Relevance": "UNKNOWN", "Explanation": "Failed to parse evaluation"}
            return result, tokens

    def calculate_cost(self, model, tokens):
        cost = 0
        if "gemini-2.5-flash" in model:
            cost = (tokens["prompt_tokens"]  * 0.30 + tokens["completion_tokens"] * 2.50) / 1_000_000

        else:
            print("Model not recognized. OpenAI cost calculation failed.")
        
        return cost

    def rag(self, query, eval_relevance=False):
        t0 = time()

        search_results = self.hybrid_search(query)
        prompt = self.build_prompt(query, search_results)

        answer, token_stats = self.llm(prompt)
        gemini_cost_rag = self.calculate_cost(self.model, token_stats)

        t1 = time()
        took = t1 - t0

        answer_data = {
            "question": query,
            "answer": answer,
            "response_time": took,
            "prompt_tokens": token_stats["prompt_tokens"],
            "completion_tokens": token_stats["completion_tokens"],
            "total_tokens": token_stats["total_tokens"],
            "gemini_cost_rag": gemini_cost_rag,
        }

        self.last_call = answer_data
        return answer_data