from sentence_transformers import CrossEncoder


class Reranker:

    def __init__(self):

        print("Reranker modeli yükleniyor...")

        self.model = CrossEncoder(
            "cross-encoder/ms-marco-MiniLM-L-6-v2"
        )

        print("Reranker hazır.")



    def rerank(self, query, results, top_k=3):


        pairs = []


        for r in results:

            text = r["chunk"]["text"]

            pairs.append(
                [
                    query,
                    text
                ]
            )


        scores = self.model.predict(
            pairs
        )


        for r, score in zip(results, scores):

            r["rerank_score"] = float(score)



        results = sorted(
            results,
            key=lambda x: x["rerank_score"],
            reverse=True
        )


        return results[:top_k]